//! Driver-side NPU blob ingestion layer.
//!
//! 1:1 translation of linux-npu-driver
//! umd/level_zero_driver/source/ext/elf_parser.cpp (+ elf_parser.hpp) and the
//! graph.cpp pieces it interacts with (Graph::initialize/parserInitialize at
//! :803-877, allocateGraphExecuteCommand at :868-877).
//!
//! The vpux_elf / vpux_hpi types the C++ links against come from the parallel
//! translations: elf::BufferManager / elf::AccessManager / DeviceBuffer /
//! BufferSpecs / ManagedBuffer from crate::vpux_loader (the npu_compiler_elf
//! core), elf::HostParsedInference from crate::vpux_hpi, the metadata types
//! from crate::vpux_hpi as well. This module supplies the driver-side
//! implementations: DriverBufferManager (elf_parser.cpp:68-253) and
//! DriverAccessManager (elf_parser.cpp:255-329) over the translated
//! VPU::VPUDeviceContext (crate::vpu::device_context). The L0 types
//! (ze_result_t, ze_graph_argument_* / GraphArgumentProperties) are plain
//! Rust enums/structs named after the L0 concepts.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::os::raw::c_void;
use std::sync::{Arc, Mutex};

use crate::elf::{ELF_MAGIC, SHF_ALLOC, SHF_EXECINSTR, VPU_SHF_PROC_DMA, VPU_SHF_PROC_SHAVE};
use crate::vpu::buffer_object::{BoType, VpuBufferObject};
use crate::vpu::command::inference_execute::{
    ElfParser as CommandElfParser, GraphProfilingQuery, VpuInferenceExecute,
};
use crate::vpu::device_context::VpuDeviceContext;
use crate::vpux_hpi::{ArchKind, DeviceDescriptor, HpiConfigs, NetworkMetadata, OvNode, Version};
use crate::vpux_loader::{
    AccessManager, BufferManager, BufferSpecs, DeviceBuffer, LoaderError, ManagedBuffer,
};
use crate::workload::TensorRef;

// ---------------------------------------------------------------------------
// L0 constants (ze_graph_ext.h). Bit positions follow the header's ordering;
// only these constants would change if the header differs.
// ---------------------------------------------------------------------------

pub const ZE_MAX_GRAPH_ARGUMENT_NAME: usize = 256;
pub const ZE_MAX_GRAPH_TENSOR_NAMES_SIZE: usize = 128;
pub const ZE_MAX_GRAPH_TENSOR_REF_DIMS: usize = 8;
pub const ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8: usize = 8;
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA: u32 = 0x1d0000;

// ze_graph_ext.h:762-771 ze_graph_properties_flag_t — the canonical values
// live in l0/graph.rs (the 1:1 graph-ext translation); the Stage-4 values
// here were off by one bit and are fixed by this re-export.
pub use crate::l0::graph::{
    ZE_GRAPH_PROPERTIES_FLAG_COMPILED, ZE_GRAPH_PROPERTIES_FLAG_LOADED_FROM_CACHE,
    ZE_GRAPH_PROPERTIES_FLAG_NO_STANDARD_ALLOCATION, ZE_GRAPH_PROPERTIES_FLAG_PRE_COMPILED,
    ZE_GRAPH_PROPERTIES_FLAG_PROFILING_ENABLED,
};

pub const ZE_GRAPH_FLAG_INPUT_GRAPH_PERSISTENT: u32 = 1 << 0;
pub const ZE_GRAPH_FLAG_DISABLE_CACHING: u32 = 1 << 1;
pub const ZE_GRAPH_FLAG_OPTIMIZE_FOR_DYNAMIC_SHAPES: u32 = 1 << 2;

// ---------------------------------------------------------------------------
// Error handling: ze_result_t + elf error kinds folded into ElfParserError.
// ---------------------------------------------------------------------------

/// ze_result_t subset used by this file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeResult {
    Success,
    ErrorUnknown,
    ErrorInvalidSize,
    ErrorInvalidNullPointer,
    ErrorInvalidArgument,
    ErrorInvalidNativeBinary,
    ErrorOutOfHostMemory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElfParserErrorKind {
    /// Thrown DriverError carrying a ze_result_t.
    Ze(ZeResult),
    /// elf::AllocError
    Alloc,
    /// elf::AccessError
    Access,
    /// elf::CompatibilityError
    Compatibility,
    /// elf::RuntimeError
    Runtime,
    /// elf::LogicError
    Logic,
    /// elf::RelocError
    Reloc,
}

#[derive(Debug, Clone)]
pub struct ElfParserError {
    pub kind: ElfParserErrorKind,
    pub message: String,
}

impl ElfParserError {
    pub fn new(kind: ElfParserErrorKind, message: impl Into<String>) -> Self {
        ElfParserError {
            kind,
            message: message.into(),
        }
    }
    pub fn ze(result: ZeResult, message: impl Into<String>) -> Self {
        Self::new(ElfParserErrorKind::Ze(result), message)
    }
    pub fn alloc(message: impl Into<String>) -> Self {
        Self::new(ElfParserErrorKind::Alloc, message)
    }
    pub fn access(message: impl Into<String>) -> Self {
        Self::new(ElfParserErrorKind::Access, message)
    }
    pub fn compatibility(message: impl Into<String>) -> Self {
        Self::new(ElfParserErrorKind::Compatibility, message)
    }
}

impl fmt::Display for ElfParserError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for ElfParserError {}

/// LoaderError -> ElfParserError for the vpux_loader trait boundaries.
impl From<LoaderError> for ElfParserError {
    fn from(e: LoaderError) -> Self {
        use crate::vpux_loader::ErrorKind as L;
        let kind = match e.kind {
            L::Alloc => ElfParserErrorKind::Alloc,
            L::Access => ElfParserErrorKind::Access,
            L::Reloc => ElfParserErrorKind::Reloc,
            L::Range | L::Sequence | L::ImplausibleState | L::Header | L::Section => {
                ElfParserErrorKind::Logic
            }
            L::Args | L::Runtime => ElfParserErrorKind::Runtime,
        };
        ElfParserError::new(kind, e.message)
    }
}

// ---------------------------------------------------------------------------
// L0 graph argument types (ze_graph_ext.h enums + graph.hpp:57-72 struct).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZeGraphArgumentType {
    #[default]
    Input,
    Output,
}

/// ze_graph_argument_precision_t.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZeGraphArgumentPrecision {
    #[default]
    Unknown,
    Fp64,
    Fp32,
    Fp16,
    Fp8E4M3,
    Fp8E5M2,
    Fp8E8M0,
    Uint64,
    Uint32,
    Uint16,
    Uint8,
    Uint4,
    Uint2,
    Int64,
    Int32,
    Int16,
    Int8,
    Int4,
    Int2,
    Bin,
    Bf16,
    Nf4,
    Fp4E2M1,
}

impl ZeGraphArgumentPrecision {
    /// ze_graph_ext.h:127-162 ze_graph_argument_precision_t wire values.
    pub fn to_wire(self) -> u32 {
        match self {
            ZeGraphArgumentPrecision::Unknown => 0x00,
            ZeGraphArgumentPrecision::Fp32 => 0x01,
            ZeGraphArgumentPrecision::Fp16 => 0x02,
            ZeGraphArgumentPrecision::Uint16 => 0x03,
            ZeGraphArgumentPrecision::Uint8 => 0x04,
            ZeGraphArgumentPrecision::Int32 => 0x05,
            ZeGraphArgumentPrecision::Int16 => 0x06,
            ZeGraphArgumentPrecision::Int8 => 0x07,
            ZeGraphArgumentPrecision::Bin => 0x08,
            ZeGraphArgumentPrecision::Bf16 => 0x09,
            ZeGraphArgumentPrecision::Uint32 => 0x0A,
            ZeGraphArgumentPrecision::Uint4 => 0x0B,
            ZeGraphArgumentPrecision::Int4 => 0x0C,
            ZeGraphArgumentPrecision::Fp64 => 0x0F,
            ZeGraphArgumentPrecision::Uint64 => 0x10,
            ZeGraphArgumentPrecision::Int64 => 0x11,
            ZeGraphArgumentPrecision::Nf4 => 0x12,
            ZeGraphArgumentPrecision::Fp8E4M3 => 0x13,
            ZeGraphArgumentPrecision::Fp8E5M2 => 0x14,
            ZeGraphArgumentPrecision::Fp8E8M0 => 0x15,
            ZeGraphArgumentPrecision::Uint2 => 0x16,
            ZeGraphArgumentPrecision::Int2 => 0x17,
            ZeGraphArgumentPrecision::Fp4E2M1 => 0x18,
        }
    }
}

/// ze_graph_argument_layout_t (the internal enum keeps the C++ name
/// mapping; the WIRE values live in to_wire — ze_graph_ext.h:166-188).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZeGraphArgumentLayout {
    #[default]
    Any,
    C,
    NC,
    CN,
    CHW,
    NCHW,
    NHWC,
    NCDHW,
    NDHWC,
}

impl ZeGraphArgumentLayout {
    /// ze_graph_ext.h:166-188 ze_graph_argument_layout_t wire values (the
    /// layouts the parser produces: elf_parser.cpp:592-601 orderToLayout).
    pub fn to_wire(self) -> u32 {
        match self {
            ZeGraphArgumentLayout::Any => 0x00,
            ZeGraphArgumentLayout::NCHW => 0x01,
            ZeGraphArgumentLayout::NHWC => 0x02,
            ZeGraphArgumentLayout::NCDHW => 0x03,
            ZeGraphArgumentLayout::NDHWC => 0x04,
            ZeGraphArgumentLayout::C => 0x60,
            ZeGraphArgumentLayout::CHW => 0x80,
            ZeGraphArgumentLayout::NC => 0xC1,
            ZeGraphArgumentLayout::CN => 0xC2,
        }
    }
}

/// ze_graph_metadata_type_t.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZeGraphMetadataType {
    #[default]
    Undefined,
    Dynamic,
    Boolean,
    Bf16,
    F16,
    F32,
    F64,
    I4,
    I8,
    I16,
    I32,
    I64,
    U1,
    U4,
    U8,
    U16,
    U32,
    U64,
}

/// GraphArgumentProperties (graph.hpp:57-72).
#[derive(Clone)]
pub struct GraphArgumentProperties {
    pub name: [u8; ZE_MAX_GRAPH_ARGUMENT_NAME],
    pub type_: ZeGraphArgumentType,
    pub dims: [u32; ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8],
    pub network_precision: ZeGraphArgumentPrecision,
    pub network_layout: ZeGraphArgumentLayout,
    pub device_precision: ZeGraphArgumentPrecision,
    pub device_layout: ZeGraphArgumentLayout,
    pub quant_reverse_scale: f32,
    pub quant_zero_point: u8,
    pub dims_count: u32,
    pub debug_friendly_name: [u8; ZE_MAX_GRAPH_ARGUMENT_NAME],
    pub associated_tensor_names: [[u8; ZE_MAX_GRAPH_ARGUMENT_NAME]; ZE_MAX_GRAPH_TENSOR_NAMES_SIZE],
    pub associated_tensor_names_count: u32,
    pub supports_dynamic_strides: bool,
}

impl Default for GraphArgumentProperties {
    fn default() -> Self {
        // C++ `GraphArgumentProperties prop = {};` zero-initializes.
        GraphArgumentProperties {
            name: [0; ZE_MAX_GRAPH_ARGUMENT_NAME],
            type_: ZeGraphArgumentType::Input,
            dims: [0; ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8],
            network_precision: ZeGraphArgumentPrecision::Unknown,
            network_layout: ZeGraphArgumentLayout::Any,
            device_precision: ZeGraphArgumentPrecision::Unknown,
            device_layout: ZeGraphArgumentLayout::Any,
            quant_reverse_scale: 0.0,
            quant_zero_point: 0,
            dims_count: 0,
            debug_friendly_name: [0; ZE_MAX_GRAPH_ARGUMENT_NAME],
            associated_tensor_names: [[0; ZE_MAX_GRAPH_ARGUMENT_NAME];
                ZE_MAX_GRAPH_TENSOR_NAMES_SIZE],
            associated_tensor_names_count: 0,
            supports_dynamic_strides: false,
        }
    }
}

impl fmt::Debug for GraphArgumentProperties {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GraphArgumentProperties")
            .field("name", &cstr_to_string(&self.name))
            .field("type_", &self.type_)
            .field("dims", &self.dims)
            .field("dims_count", &self.dims_count)
            .field("network_precision", &self.network_precision)
            .field("network_layout", &self.network_layout)
            .field("device_precision", &self.device_precision)
            .field("device_layout", &self.device_layout)
            .finish()
    }
}

/// ze_graph_argument_metadata_t.
#[derive(Clone)]
pub struct ZeGraphArgumentMetadata {
    pub stype: u32,
    pub type_: ZeGraphArgumentType,
    pub friendly_name: [u8; ZE_MAX_GRAPH_ARGUMENT_NAME],
    pub data_type: ZeGraphMetadataType,
    pub shape: [u64; ZE_MAX_GRAPH_TENSOR_REF_DIMS],
    pub shape_size: u32,
    pub tensor_names: [[u8; ZE_MAX_GRAPH_ARGUMENT_NAME]; ZE_MAX_GRAPH_TENSOR_NAMES_SIZE],
    pub tensor_names_count: u32,
    pub input_name: [u8; ZE_MAX_GRAPH_ARGUMENT_NAME],
}

impl Default for ZeGraphArgumentMetadata {
    fn default() -> Self {
        // C++ `args.emplace_back()` / `= {}` zero-initializes (stype 0 included).
        ZeGraphArgumentMetadata {
            stype: 0,
            type_: ZeGraphArgumentType::Input,
            friendly_name: [0; ZE_MAX_GRAPH_ARGUMENT_NAME],
            data_type: ZeGraphMetadataType::Undefined,
            shape: [0; ZE_MAX_GRAPH_TENSOR_REF_DIMS],
            shape_size: 0,
            tensor_names: [[0; ZE_MAX_GRAPH_ARGUMENT_NAME]; ZE_MAX_GRAPH_TENSOR_NAMES_SIZE],
            tensor_names_count: 0,
            input_name: [0; ZE_MAX_GRAPH_ARGUMENT_NAME],
        }
    }
}

/// std::map<uint32_t, DeviceBufferStrides> (graph.hpp ArgumentStridesMap) —
/// the command layer's type (vpu/command/command.rs:62), shared so the L0
/// surface and the commands agree on one map type.
pub use crate::vpu::command::command::ArgumentStridesMap;

/// memcpy(dst, src, sizeof(dst) - 1) for the fixed-size L0 name fields.
fn copy_bytes<const N: usize>(dst: &mut [u8; N], src: &[u8; N]) {
    dst[..N - 1].copy_from_slice(&src[..N - 1]);
}

fn cstr_to_string(bytes: &[u8]) -> String {
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..len]).into_owned()
}

// ---------------------------------------------------------------------------
// vpux_elf contract types shared with the HPI/loader translations.
// ---------------------------------------------------------------------------

/// elf::DType (metadata_primitives.hpp:46-73). Values are wire values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DType {
    NotSet = 0,
    Fp64 = 1,
    Fp32 = 2,
    Fp16 = 3,
    F8E5M2 = 4,
    U64 = 5,
    U32 = 6,
    U16 = 7,
    U8 = 8,
    I64 = 9,
    I32 = 10,
    I16 = 11,
    I8 = 12,
    I4 = 13,
    I2 = 14,
    I4X = 15,
    Bin = 16,
    Log = 17,
    I2X = 18,
    Bfp16 = 19,
    U4 = 20,
    F8E4M3Fn = 21,
    F8E8M0 = 22,
    F4E2M1 = 23,
}

impl DType {
    pub fn from_u32(v: u32) -> DType {
        match v {
            1 => DType::Fp64,
            2 => DType::Fp32,
            3 => DType::Fp16,
            4 => DType::F8E5M2,
            5 => DType::U64,
            6 => DType::U32,
            7 => DType::U16,
            8 => DType::U8,
            9 => DType::I64,
            10 => DType::I32,
            11 => DType::I16,
            12 => DType::I8,
            13 => DType::I4,
            14 => DType::I2,
            15 => DType::I4X,
            16 => DType::Bin,
            17 => DType::Log,
            18 => DType::I2X,
            19 => DType::Bfp16,
            20 => DType::U4,
            21 => DType::F8E4M3Fn,
            22 => DType::F8E8M0,
            23 => DType::F4E2M1,
            _ => DType::NotSet,
        }
    }
}

/// elf::OVNodeType (metadata_primitives.hpp). The vpux_hpi OvNode carries the
/// raw 4-byte enum value (node_type); this converts it for the comparisons in
/// get_argument_metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum OVNodeType {
    Undefined = 0,
    Dynamic = 1,
    Boolean = 2,
    Bf16 = 3,
    F16 = 4,
    F32 = 5,
    F64 = 6,
    I4 = 7,
    I8 = 8,
    I16 = 9,
    I32 = 10,
    I64 = 11,
    U1 = 12,
    U4 = 13,
    U8 = 14,
    U16 = 15,
    U32 = 16,
    U64 = 17,
}

impl OVNodeType {
    pub fn from_u32(v: u32) -> OVNodeType {
        match v {
            1 => OVNodeType::Dynamic,
            2 => OVNodeType::Boolean,
            3 => OVNodeType::Bf16,
            4 => OVNodeType::F16,
            5 => OVNodeType::F32,
            6 => OVNodeType::F64,
            7 => OVNodeType::I4,
            8 => OVNodeType::I8,
            9 => OVNodeType::I16,
            10 => OVNodeType::I32,
            11 => OVNodeType::I64,
            12 => OVNodeType::U1,
            13 => OVNodeType::U4,
            14 => OVNodeType::U8,
            15 => OVNodeType::U16,
            16 => OVNodeType::U32,
            17 => OVNodeType::U64,
            _ => OVNodeType::Undefined,
        }
    }
}

/// metadata_primitives.hpp: MAX_METADATA_IO.
pub const MAX_METADATA_IO: usize = 32;
pub const MAX_STRING_LEN: usize = 256;
pub const TENSOR_REF_FLAG_DYNAMIC_STRIDES_SUPPORT: u8 = 0x1;

// PCI device ids (vpu_hw_37xx/40xx/50xx/60xx.hpp).
pub const PCI_DEVICE_ID_MTL: u32 = 0x7d1d;
pub const PCI_DEVICE_ID_ARL: u32 = 0xad1d;
pub const PCI_DEVICE_ID_LNL: u32 = 0x643e;
pub const PCI_DEVICE_ID_PTL_P: u32 = 0xb03e;
pub const PCI_DEVICE_ID_WCL: u32 = 0xfd3e;
pub const PCI_DEVICE_ID_NVL: u32 = 0xd71d;

// ---------------------------------------------------------------------------
// elf::HostParsedInference boundary (vpux_hpi.hpp:53+): implemented by the
// vpux_hpi translation. The C++ copy constructor maps to copy_hpi().
// ---------------------------------------------------------------------------

pub trait HostParsedInference: Send + Sync {
    /// elf::HostParsedInference::load (throws on failure).
    fn load(&self) -> Result<(), ElfParserError>;
    fn get_metadata(&self) -> Option<Arc<NetworkMetadata>>;
    fn get_parsed_inference(&self) -> DeviceBuffer;
    fn get_input_buffers(&self) -> Vec<DeviceBuffer>;
    fn get_output_buffers(&self) -> Vec<DeviceBuffer>;
    fn get_prof_buffers(&self) -> Vec<DeviceBuffer>;
    fn get_allocated_buffers(&self) -> Vec<DeviceBuffer>;
    /// applyInputOutput (throws RelocError/LogicError/...).
    fn apply_input_output(
        &self,
        inputs: Vec<DeviceBuffer>,
        outputs: Vec<DeviceBuffer>,
        profiling: Vec<DeviceBuffer>,
    ) -> Result<(), ElfParserError>;
    fn update_shared_scratch_buffers(
        &self,
        buffers: Vec<DeviceBuffer>,
    ) -> Result<(), ElfParserError>;
    /// HostParsedInference(const HostParsedInference&) copy constructor.
    fn copy_hpi(&self) -> Result<Arc<dyn HostParsedInference>, ElfParserError>;
    /// zeolite diagnostic extension (not a C++ API): the bytes of an
    /// allocated/known section by name, through VPUXLoader's Reader surface.
    fn debug_section_bytes(&self, _name: &str) -> Option<Vec<u8>> {
        None
    }
}

/// Factory standing in for `std::make_shared<elf::HostParsedInference>(
/// bufferManager, accessManager, config, &devDesc)` — the vpux_hpi
/// translation provides it. Judgment call: the C++ passes the concrete
/// DriverBufferManager*/DriverAccessManager* pointers; the Rust factory takes
/// them by their concrete types so the HPI can construct VPUXLoaders over the
/// same objects without trait-object downcasts.
pub type HostParsedInferenceFactory = fn(
    buffer: Arc<DriverBufferManager>,
    access: &DriverAccessManager,
    config: HpiConfigs,
    dev_desc: &DeviceDescriptor,
) -> Result<Arc<dyn HostParsedInference>, ElfParserError>;

// ---------------------------------------------------------------------------
// Bo helpers (VPUBufferObject methods used by elf_parser.cpp)
// ---------------------------------------------------------------------------

fn bo_base_ptr(bo: &VpuBufferObject) -> usize {
    bo.get_base_pointer() as usize
}

fn bo_is_in_range(bo: &VpuBufferObject, ptr: usize) -> bool {
    let base = bo_base_ptr(bo);
    ptr >= base && ptr < base + bo.get_alloc_size()
}

/// VPUBufferObject::getVPUAddr(const void *ptr).
fn bo_vpu_addr_at(bo: &VpuBufferObject, ptr: usize) -> u64 {
    bo.get_vpu_addr_of(ptr as *const c_void)
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

// ---------------------------------------------------------------------------
// BlobContainer (blob_container.hpp). Rust owns a copy of the bytes where the
// C++ borrows the user pointer; `backing_store` mirrors the C++ ownership
// variant.
// ---------------------------------------------------------------------------

pub struct BlobContainer {
    blob: Vec<u8>,
    backing_store: bool,
    npu_bo: Option<Arc<VpuBufferObject>>,
    pub compatibility_string: String,
}

impl BlobContainer {
    /// BlobContainer(ptr, size) — no backing store.
    pub fn new_borrowed(bytes: Vec<u8>) -> Self {
        BlobContainer {
            blob: bytes,
            backing_store: false,
            npu_bo: None,
            compatibility_string: String::new(),
        }
    }

    /// BlobContainer(unique_ptr<uint8_t[]>, size, compStr) — owned memory.
    pub fn with_backing_store(bytes: Vec<u8>) -> Self {
        BlobContainer {
            blob: bytes,
            backing_store: true,
            npu_bo: None,
            compatibility_string: String::new(),
        }
    }

    /// BlobContainer(ptr, size, shared_ptr<VPUBufferObject>).
    pub fn with_npu_buffer(bytes: Vec<u8>, bo: Arc<VpuBufferObject>) -> Self {
        BlobContainer {
            blob: bytes,
            backing_store: false,
            npu_bo: Some(bo),
            compatibility_string: String::new(),
        }
    }

    pub fn ptr(&self) -> usize {
        self.blob.as_ptr() as usize
    }

    pub fn size(&self) -> usize {
        self.blob.len()
    }

    pub fn bytes(&self) -> &[u8] {
        &self.blob
    }

    /// blob_container.hpp:44 — true when the container owns the memory or
    /// holds an imported NPU buffer.
    pub fn has_backing_store(&self) -> bool {
        self.backing_store || self.npu_bo.is_some()
    }

    pub fn get_npu_buffer(&self) -> Option<Arc<VpuBufferObject>> {
        self.npu_bo.clone()
    }

    pub fn set_npu_buffer(&mut self, bo: Arc<VpuBufferObject>) {
        self.npu_bo = Some(bo);
    }
}

// ---------------------------------------------------------------------------
// DriverBufferManager (elf_parser.cpp:68-253): the driver's elf::BufferManager.
// ---------------------------------------------------------------------------

/// Finalized scratch memory slice within the shared scratch allocation
/// (elf_parser.cpp:58-63).
#[derive(Debug, Clone, Copy)]
pub struct ScratchSlice {
    pub type_: BoType,
    pub offset: u64,
    pub size: u64,
}

struct DriverBufferManagerInner {
    /// std::map<const void *, shared_ptr, std::greater> — keyed by the CPU
    /// base pointer; ordered ascending so `range(..=ptr).next_back()` mirrors
    /// lower_bound under std::greater.
    traced_elf_parser_buffers: BTreeMap<usize, Arc<VpuBufferObject>>,
    shared_scratch_size: HashMap<BoType, usize>,
    scratch_slices: Vec<ScratchSlice>,
    scratch_collected: bool,
}

pub struct DriverBufferManager {
    ctx: Arc<VpuDeviceContext>,
    // Judgment call: the C++ guards only the map with a mutex and leaves the
    // scratch bookkeeping unguarded; one inner mutex covers both here.
    inner: Mutex<DriverBufferManagerInner>,
}

impl DriverBufferManager {
    pub fn new(ctx: Arc<VpuDeviceContext>) -> Self {
        DriverBufferManager {
            ctx,
            inner: Mutex::new(DriverBufferManagerInner {
                traced_elf_parser_buffers: BTreeMap::new(),
                shared_scratch_size: HashMap::new(),
                scratch_slices: Vec::new(),
                scratch_collected: false,
            }),
        }
    }

    // elf_parser.cpp:74-82
    pub fn get_buffer_type(flag: u64) -> BoType {
        if flag & SHF_EXECINSTR != 0 {
            return BoType::WRITE_COMBINE_FW;
        }

        if flag & VPU_SHF_PROC_SHAVE != 0 {
            return BoType::WRITE_COMBINE_SHAVE;
        }

        BoType::WRITE_COMBINE_DMA
    }

    // elf_parser.cpp:217-230
    pub fn find_buffer(&self, ptr: usize) -> Option<Arc<VpuBufferObject>> {
        let inner = self.inner.lock().unwrap();
        // lower_bound on a std::greater-ordered map = greatest key <= ptr.
        let (_, bo) = inner.traced_elf_parser_buffers.range(..=ptr).next_back()?;
        if !bo_is_in_range(bo, ptr) {
            return None;
        }

        Some(bo.clone())
    }

    // elf_parser.cpp:232-241
    pub fn append(&self, bo: Arc<VpuBufferObject>) -> Result<(), ElfParserError> {
        let ptr = bo_base_ptr(&bo);
        if self.find_buffer(ptr).is_some() {
            return Ok(());
        }

        let mut inner = self.inner.lock().unwrap();
        if inner.traced_elf_parser_buffers.contains_key(&ptr) {
            return Err(ElfParserError::alloc("Failed to trace external buffer"));
        }
        inner.traced_elf_parser_buffers.insert(ptr, bo);
        Ok(())
    }

    // elf_parser.cpp:897-900 (ElfParser::getSharedScratchSize)
    pub fn shared_scratch_size(&self) -> HashMap<BoType, usize> {
        self.inner.lock().unwrap().shared_scratch_size.clone()
    }

    pub fn scratch_slices(&self) -> Vec<ScratchSlice> {
        self.inner.lock().unwrap().scratch_slices.clone()
    }

    // elf_parser.cpp:493 (HostParsedInferenceManager::load sets the flag)
    pub fn set_scratch_collected(&self, collected: bool) {
        self.inner.lock().unwrap().scratch_collected = collected;
    }
}

impl BufferManager for DriverBufferManager {
    // elf_parser.cpp:84-154
    fn allocate(&self, buff_specs: &BufferSpecs) -> Result<DeviceBuffer, LoaderError> {
        let alloc_err = |m: &str| LoaderError {
            kind: crate::vpux_loader::ErrorKind::Alloc,
            message: m.to_string(),
        };
        let range = Self::get_buffer_type(buff_specs.proc_flags);

        // If zero-sized buffer is requested, return only NPU address from
        // required range. Use unmappable allocation to quickly deallocate
        // buffer at function exit (elf_parser.cpp:93-104).
        if buff_specs.size == 0 {
            const ALLOC_SIZE: u64 = 1;
            let bo = self
                .ctx
                .create_untracked_buffer_object(
                    ALLOC_SIZE as usize,
                    VpuBufferObject::convert_to_unmappable(range),
                )
                .ok_or_else(|| alloc_err("Failed to get zero-sized buffer"))?;

            return Ok(DeviceBuffer::new(
                std::ptr::null_mut(),
                bo.get_vpu_addr(),
                buff_specs.size as usize,
            ));
        }

        // If buffer is sharable, return empty DeviceBuffer. We only keep
        // track of the shared scratch size for this inference here. The
        // buffer will be added on submission (elf_parser.cpp:106-136).
        if buff_specs.is_sharable()
            && (range == BoType::WRITE_COMBINE_DMA || range == BoType::WRITE_COMBINE_SHAVE)
        {
            let mut inner = self.inner.lock().unwrap();
            if inner.scratch_collected {
                // "Scratch skip (not collecting)" (:110-117).
                return Ok(DeviceBuffer::default());
            }

            let buffer_type = VpuBufferObject::convert_to_unmappable(range);
            let align = if buff_specs.alignment != 0 {
                buff_specs.alignment
            } else {
                1
            };
            let current = inner
                .shared_scratch_size
                .get(&buffer_type)
                .copied()
                .unwrap_or(0) as u64;
            let aligned = align_up(current, align);
            let offset = aligned;
            inner
                .shared_scratch_size
                .insert(buffer_type, (aligned + buff_specs.size) as usize);
            inner.scratch_slices.push(ScratchSlice {
                type_: buffer_type,
                offset,
                size: buff_specs.size,
            });

            let total = aligned + buff_specs.size;
            drop(inner);
            self.ctx.scratch_cache_preload(total as usize, buffer_type);

            return Ok(DeviceBuffer::default());
        }

        let bo = self
            .ctx
            .create_untracked_buffer_object(buff_specs.size as usize, range)
            .ok_or_else(|| alloc_err("Failed to allocate device buffer"))?;

        let ptr = bo_base_ptr(&bo);
        let vpu_addr = bo.get_vpu_addr();
        let mut inner = self.inner.lock().unwrap();
        if inner.traced_elf_parser_buffers.contains_key(&ptr) {
            // emplace failed (:148-149).
            return Err(alloc_err("Failed to trace new device buffer"));
        }
        inner.traced_elf_parser_buffers.insert(ptr, bo);

        Ok(DeviceBuffer::new(
            ptr as *mut u8,
            vpu_addr,
            buff_specs.size as usize,
        ))
    }

    // elf_parser.cpp:156-180
    fn deallocate(&self, dev_address: &mut DeviceBuffer) {
        // Check if shared scratch buffer (:164-167).
        if dev_address.cpu_addr().is_null() {
            return;
        }

        let mut inner = self.inner.lock().unwrap();
        if inner
            .traced_elf_parser_buffers
            .remove(&(dev_address.cpu_addr() as usize))
            .is_none()
        {
            // "Could not find a buffer to deallocate" (:171-177).
        }
    }

    // elf_parser.cpp:182-184
    fn lock(&self, _dev_address: &DeviceBuffer) {}

    // elf_parser.cpp:185-187
    fn unlock(&self, _dev_address: &DeviceBuffer) {}

    // elf_parser.cpp:189-215
    fn copy(&self, to: &mut DeviceBuffer, from: &[u8]) -> Result<usize, LoaderError> {
        let count = from.len();
        if count == 0 {
            return Ok(0);
        }

        let Some(bo) = self.find_buffer(to.cpu_addr() as usize) else {
            return Ok(0); // "Failed to find a buffer" (:204-207).
        };

        let base = bo.get_base_pointer();
        let offset = to.cpu_addr() as usize - bo_base_ptr(&bo);
        if offset + count > bo.get_alloc_size() {
            return Ok(0); // "Failed to copy a buffer" (:209-212).
        }
        unsafe {
            std::ptr::copy_nonoverlapping(from.as_ptr(), base.add(offset), count);
        }
        Ok(count)
    }
}

// ---------------------------------------------------------------------------
// DriverAccessManager (elf_parser.cpp:255-329): the driver's elf::AccessManager
// over the BlobContainer (the DDRStandardEmplace path).
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct DriverAccessManager {
    buffer_manager: Arc<DriverBufferManager>,
    blob_container: Arc<BlobContainer>,
    size: usize,
}

impl DriverAccessManager {
    // elf_parser.cpp:257-260
    pub fn new(blob: Arc<BlobContainer>, manager: Arc<DriverBufferManager>) -> Self {
        let size = blob.size();
        DriverAccessManager {
            buffer_manager: manager,
            blob_container: blob,
            size,
        }
    }

    // elf_parser.cpp:322-325 — note the driver's variant also treats
    // SHF_ALLOC as NPU access (unlike the loader-side utils::hasNPUAccess).
    fn has_npu_access(flags: u64) -> bool {
        flags & (SHF_EXECINSTR | VPU_SHF_PROC_DMA | VPU_SHF_PROC_SHAVE | SHF_ALLOC) != 0
    }
}

impl AccessManager for DriverAccessManager {
    fn size(&self) -> usize {
        self.size
    }

    /// DDRAccessManagerBase::read / readExternal (elf_parser.cpp:311-319).
    fn read(&self, offset: usize, buf: &mut [u8]) -> Result<(), LoaderError> {
        let access_err = |m: &str| LoaderError {
            kind: crate::vpux_loader::ErrorKind::Access,
            message: m.to_string(),
        };
        if offset > self.size || buf.len() > self.size - offset {
            return Err(access_err("Read request out of bounds"));
        }
        buf.copy_from_slice(&self.blob_container.bytes()[offset..offset + buf.len()]);
        Ok(())
    }

    // elf_parser.cpp:268-309
    fn read_internal(
        &self,
        bm: &dyn BufferManager,
        offset: usize,
        specs: &BufferSpecs,
    ) -> Result<ManagedBuffer, LoaderError> {
        if specs.size > self.size as u64 || offset > self.size - specs.size as usize {
            return Err(LoaderError {
                kind: crate::vpux_loader::ErrorKind::Access,
                message: "Read request out of bounds".into(),
            });
        }

        let blob = self.blob_container.clone();
        let start = blob.ptr() + offset;

        if blob.has_backing_store() && specs.proc_flags == (VPU_SHF_PROC_DMA | SHF_ALLOC) {
            if let Some(bo) = blob.get_npu_buffer() {
                // StaticBuffer stores CPU VA only, using "resetBuffer" we can
                // assign NPU VA to it (:280-285).
                let mut npu_buffer = ManagedBuffer::static_new(start as *mut u8, *specs);
                let vpu_addr = bo_vpu_addr_at(&bo, start);
                npu_buffer.reset_buffer(DeviceBuffer::new(
                    start as *mut u8,
                    vpu_addr,
                    specs.size as usize,
                ));

                self.buffer_manager.append(bo).map_err(|e| LoaderError {
                    kind: crate::vpux_loader::ErrorKind::Alloc,
                    message: e.message,
                })?;
                return Ok(npu_buffer);
            }
        }

        if Self::has_npu_access(specs.proc_flags) {
            // AllocatedDeviceBuffer is a wrapper over a buffer allocated by
            // DriverBufferManager (:289-295).
            let buffer = ManagedBuffer::allocated_new(bm, *specs)?;
            let mut dev_buffer = buffer.get_buffer();
            let count = dev_buffer.size();
            bm.copy(&mut dev_buffer, &blob.bytes()[offset..offset + count])?;
            return Ok(buffer);
        }

        if blob.has_backing_store() {
            // StaticBuffer is a wrapper over a raw pointer (:297-301).
            return Ok(ManagedBuffer::static_new(start as *mut u8, *specs));
        }

        // DynamicBuffer is a wrapper over a std::vector (:303-308); the C++
        // memcpys the section bytes in after construction.
        let buffer = ManagedBuffer::dynamic_new(*specs)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.blob_container.bytes().as_ptr().add(offset),
                buffer.get_buffer().cpu_addr(),
                specs.size as usize,
            );
        }
        Ok(buffer)
    }
}

// ---------------------------------------------------------------------------
// HostParsedInference helpers (elf_parser.cpp:331-533).
// ---------------------------------------------------------------------------

// elf_parser.cpp:363-379
fn to_arch_kind(device_id: u32) -> ArchKind {
    match device_id {
        PCI_DEVICE_ID_MTL | PCI_DEVICE_ID_ARL => ArchKind::Npu3720,
        PCI_DEVICE_ID_LNL => ArchKind::Npu4000,
        PCI_DEVICE_ID_PTL_P => ArchKind::Npu5010,
        PCI_DEVICE_ID_WCL => ArchKind::Npu5020,
        PCI_DEVICE_ID_NVL => ArchKind::Npu6010,
        _ => ArchKind::Unknown,
    }
}

// elf_parser.hpp:143-153 (toVersion<elf::Version>)
fn to_version(ver: u64) -> Version {
    let major = (ver >> 16) & u64::from(u16::MAX);
    let minor = ver & u64::from(u16::MAX);
    Version::new(major as u32, minor as u32, 0)
}

// elf_parser.cpp:381-429
fn create_host_parsed_inference(
    ctx: &VpuDeviceContext,
    buffer_manager: &Arc<DriverBufferManager>,
    access: &DriverAccessManager,
    error_msg: &mut String,
    factory: &HostParsedInferenceFactory,
) -> Result<Option<Arc<dyn HostParsedInference>>, ElfParserError> {
    let mut config = HpiConfigs::default();
    config.nn_version = to_version(ctx.get_fw_mapped_inference_version());
    config.arch_kind = to_arch_kind(ctx.get_pci_dev_id());

    let mut dev_desc = DeviceDescriptor::default();

    dev_desc.size = std::mem::size_of::<DeviceDescriptor>() as u64;
    let caps = ctx.get_device_capabilities();
    dev_desc.device_id = caps.device_id;
    dev_desc.revision = caps.device_revision;
    // std::bitset<32>(tileConfig).count() (:395-396). initializeCaps already
    // inverted the KMD fuse-off mask, so tile_config counts ENABLED tiles.
    dev_desc.tile_count = caps.tile_config.count_ones();

    match factory(buffer_manager.clone(), access, config, &dev_desc) {
        Ok(hpi) => Ok(Some(hpi)),
        // catch (const elf::AllocError &) -> ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY (:401-405).
        Err(e) if e.kind == ElfParserErrorKind::Alloc => {
            error_msg.push_str(&e.message);
            error_msg.push('\n');
            Err(ElfParserError::ze(
                ZeResult::ErrorOutOfHostMemory,
                "Failed to create elf::HostParsedInference, type: elf::AllocError",
            ))
        }
        // catch (elf::CompatibilityError &) -> ZE_RESULT_ERROR_INVALID_NATIVE_BINARY (:406-411).
        Err(e) if e.kind == ElfParserErrorKind::Compatibility => {
            error_msg.push_str(&e.message);
            error_msg.push('\n');
            Err(ElfParserError::ze(
                ZeResult::ErrorInvalidNativeBinary,
                "Failed to create elf::HostParsedInference, type: elf::CompatibilityError",
            ))
        }
        // RuntimeError / LogicError / std::exception / unknown: log and
        // return nullptr (:412-428).
        Err(e) => {
            error_msg.push_str(&e.message);
            error_msg.push('\n');
            Ok(None)
        }
    }
}

// elf_parser.cpp:431-457
fn copy_host_parsed_inference(
    hpi: &Arc<dyn HostParsedInference>,
) -> Result<Arc<dyn HostParsedInference>, ElfParserError> {
    match hpi.copy_hpi() {
        Ok(copy) => Ok(copy),
        // catch (elf::AllocError) -> OUT_OF_HOST_MEMORY (:436-439).
        Err(e) if e.kind == ElfParserErrorKind::Alloc => Err(ElfParserError::ze(
            ZeResult::ErrorOutOfHostMemory,
            format!("Failed to copy elf::HostParsedInference: {}", e.message),
        )),
        // catch (elf::CompatibilityError) -> INVALID_NATIVE_BINARY (:440-443).
        Err(e) if e.kind == ElfParserErrorKind::Compatibility => Err(ElfParserError::ze(
            ZeResult::ErrorInvalidNativeBinary,
            format!("Failed to copy elf::HostParsedInference: {}", e.message),
        )),
        // RuntimeError / LogicError / std::exception / unknown all fall
        // through to throw DriverError(ZE_RESULT_ERROR_UNKNOWN) (:456).
        Err(e) => Err(ElfParserError::ze(
            ZeResult::ErrorUnknown,
            format!("Failed to copy elf::HostParsedInference: {}", e.message),
        )),
    }
}

// elf_parser.cpp:459-485
fn load_host_parsed_inference(hpi: &Arc<dyn HostParsedInference>) -> Result<(), ElfParserError> {
    match hpi.load() {
        Ok(()) => Ok(()),
        // catch (elf::AllocError) -> OUT_OF_HOST_MEMORY (:464-467).
        Err(e) if e.kind == ElfParserErrorKind::Alloc => Err(ElfParserError::ze(
            ZeResult::ErrorOutOfHostMemory,
            format!("Failed to load elf::HostParsedInference: {}", e.message),
        )),
        // catch (elf::CompatibilityError) -> INVALID_NATIVE_BINARY (:468-471).
        Err(e) if e.kind == ElfParserErrorKind::Compatibility => Err(ElfParserError::ze(
            ZeResult::ErrorInvalidNativeBinary,
            format!("Failed to load elf::HostParsedInference: {}", e.message),
        )),
        // RuntimeError / LogicError / std::exception / unknown -> UNKNOWN (:472-484).
        Err(e) => Err(ElfParserError::ze(
            ZeResult::ErrorUnknown,
            format!("Failed to load elf::HostParsedInference: {}", e.message),
        )),
    }
}

/// HostParsedInferenceManager (elf_parser.hpp:47-67).
pub struct HostParsedInferenceManager {
    inner: Mutex<HostParsedInferenceManagerInner>,
    buffer_manager: Arc<DriverBufferManager>,
}

struct HostParsedInferenceManagerInner {
    hpis: Vec<Arc<dyn HostParsedInference>>,
    /// std::once_flag equivalent: Some once load() has succeeded (failures
    /// retry, matching call_once semantics for a throwing callback).
    load_flag: bool,
}

impl HostParsedInferenceManager {
    // elf_parser.hpp:49-53
    pub fn new(
        hpi: Arc<dyn HostParsedInference>,
        buffer_manager: Arc<DriverBufferManager>,
    ) -> Self {
        HostParsedInferenceManager {
            inner: Mutex::new(HostParsedInferenceManagerInner {
                hpis: vec![hpi],
                load_flag: false,
            }),
            buffer_manager,
        }
    }

    // elf_parser.hpp:55-58
    pub fn head(&self) -> Arc<dyn HostParsedInference> {
        self.inner.lock().unwrap().hpis[0].clone()
    }

    // elf_parser.cpp:487-496
    pub fn load(&self) -> Result<(), ElfParserError> {
        let mut inner = self.inner.lock().unwrap();
        if inner.load_flag {
            return Ok(());
        }
        let res = load_host_parsed_inference(&inner.hpis[0]);
        // dynamic_cast<DriverBufferManager *> + bm->scratchCollected = true (:491-494).
        if res.is_ok() {
            self.buffer_manager.set_scratch_collected(true);
            inner.load_flag = true;
        }
        res
    }

    // elf_parser.cpp:498-518
    pub fn acquire(&self) -> Option<Arc<dyn HostParsedInference>> {
        // catch (const DriverError &) -> nullptr (:514-517).
        match self.acquire_inner() {
            Ok(hpi) => hpi,
            Err(e) => {
                eprintln!("ZDEBUG: acquire_inner error: {e:?}");
                None
            }
        }
    }

    fn acquire_inner(&self) -> Result<Option<Arc<dyn HostParsedInference>>, ElfParserError> {
        self.load()?;

        let mut inner = self.inner.lock().unwrap();
        for hpi in &inner.hpis {
            // hpi.use_count() == 1 — only the manager's vector holds it.
            if Arc::strong_count(hpi) == 1 {
                return Ok(Some(hpi.clone()));
            }
        }
        let hpi = copy_host_parsed_inference(&inner.hpis[0])?;
        inner.hpis.push(hpi.clone());

        Ok(Some(hpi))
    }
}

// ---------------------------------------------------------------------------
// Tensor metadata -> L0 argument properties (elf_parser.cpp:539-734).
// ---------------------------------------------------------------------------

// elf_parser.cpp:539-590
fn get_tensor_precision(type_: DType) -> ZeGraphArgumentPrecision {
    match type_ {
        DType::NotSet => ZeGraphArgumentPrecision::Unknown,
        DType::Fp64 => ZeGraphArgumentPrecision::Fp64,
        DType::Fp32 => ZeGraphArgumentPrecision::Fp32,
        DType::Fp16 => ZeGraphArgumentPrecision::Fp16,
        DType::F8E4M3Fn => ZeGraphArgumentPrecision::Fp8E4M3,
        DType::F8E5M2 => ZeGraphArgumentPrecision::Fp8E5M2,
        DType::F8E8M0 => ZeGraphArgumentPrecision::Fp8E8M0,
        DType::U64 => ZeGraphArgumentPrecision::Uint64,
        DType::U32 => ZeGraphArgumentPrecision::Uint32,
        DType::U16 => ZeGraphArgumentPrecision::Uint16,
        DType::U8 => ZeGraphArgumentPrecision::Uint8,
        DType::U4 => ZeGraphArgumentPrecision::Uint4,
        DType::I2X => ZeGraphArgumentPrecision::Uint2,
        DType::I64 => ZeGraphArgumentPrecision::Int64,
        DType::I32 => ZeGraphArgumentPrecision::Int32,
        DType::I16 => ZeGraphArgumentPrecision::Int16,
        DType::I8 => ZeGraphArgumentPrecision::Int8,
        DType::I4 => ZeGraphArgumentPrecision::Int4,
        DType::I2 => ZeGraphArgumentPrecision::Int2,
        DType::Bin => ZeGraphArgumentPrecision::Bin,
        DType::Bfp16 => ZeGraphArgumentPrecision::Bf16,
        DType::I4X => ZeGraphArgumentPrecision::Nf4,
        DType::F4E2M1 => ZeGraphArgumentPrecision::Fp4E2M1,
        // default (:587-588) — DType_LOG and anything unknown.
        _ => ZeGraphArgumentPrecision::Unknown,
    }
}

// elf_parser.cpp:592-600
const ORDER_TO_LAYOUT: [(u64, ZeGraphArgumentLayout); 8] = [
    (0x1, ZeGraphArgumentLayout::C),
    (0x12, ZeGraphArgumentLayout::NC),
    (0x21, ZeGraphArgumentLayout::CN),
    (0x123, ZeGraphArgumentLayout::CHW),
    (0x1234, ZeGraphArgumentLayout::NCHW),
    (0x1342, ZeGraphArgumentLayout::NHWC),
    (0x12345, ZeGraphArgumentLayout::NCDHW),
    (0x13452, ZeGraphArgumentLayout::NDHWC),
];

// elf_parser.cpp:602
const DIM_N: u64 = 0;
const DIM_C: u64 = 1;
const DIM_H: u64 = 2;
const DIM_W: u64 = 3;
const DIM_D: u64 = 4;

// elf_parser.cpp:604-611
const STRIDES_TO_LAYOUT: [([u64; 5], ZeGraphArgumentLayout); 7] = [
    ([DIM_C, 0, 0, 0, 0], ZeGraphArgumentLayout::C),
    ([DIM_N, DIM_C, 0, 0, 0], ZeGraphArgumentLayout::NC),
    ([DIM_C, DIM_H, DIM_W, 0, 0], ZeGraphArgumentLayout::CHW),
    ([DIM_N, DIM_C, DIM_H, DIM_W, 0], ZeGraphArgumentLayout::NCHW),
    ([DIM_N, DIM_H, DIM_W, DIM_C, 0], ZeGraphArgumentLayout::NHWC),
    (
        [DIM_N, DIM_C, DIM_D, DIM_H, DIM_W],
        ZeGraphArgumentLayout::NCDHW,
    ),
    (
        [DIM_N, DIM_D, DIM_H, DIM_W, DIM_C],
        ZeGraphArgumentLayout::NDHWC,
    ),
];

// elf_parser.cpp:613-657. The nullptr check becomes the Option.
fn compute_layout_from_stride(strides: Option<&[u64]>) -> ZeGraphArgumentLayout {
    const TENSOR_5D_STRIDE_MAX: usize = 6;
    const TENSOR_4D_MAX: usize = 5;

    let Some(strides) = strides else {
        return ZeGraphArgumentLayout::Any; // "Invalid pointer" (:618-621).
    };

    let stride_size = strides.len();

    if stride_size == TENSOR_5D_STRIDE_MAX {
        // Supported layouts: NCDHW, NDHWC (:627-629).
        const TENSOR_5D_STRIDE_C: usize = 2;
        const TENSOR_5D_STRIDE_D: usize = 3;

        // std::max_element returns the FIRST maximal element.
        let mut max_stride_index = TENSOR_5D_STRIDE_C;
        for i in TENSOR_5D_STRIDE_C..stride_size {
            if strides[i] > strides[max_stride_index] {
                max_stride_index = i;
            }
        }
        if max_stride_index == TENSOR_5D_STRIDE_C {
            return ZeGraphArgumentLayout::NCDHW;
        } else if max_stride_index == TENSOR_5D_STRIDE_D {
            return ZeGraphArgumentLayout::NDHWC;
        }
    } else if stride_size == TENSOR_4D_MAX {
        // Supported layouts: NCHW, NHWC (:640-643).
        const TENSOR_4D_STRIDE_C: usize = 2;
        const TENSOR_4D_STRIDE_H: usize = 3;
        const TENSOR_4D_STRIDE_W: usize = 4;

        let mut max_stride_val = strides[TENSOR_4D_STRIDE_C];
        for i in TENSOR_4D_STRIDE_C..stride_size {
            if strides[i] > max_stride_val {
                max_stride_val = strides[i];
            }
        }
        if max_stride_val == strides[TENSOR_4D_STRIDE_C]
            && strides[TENSOR_4D_STRIDE_H] >= strides[TENSOR_4D_STRIDE_W]
        {
            return ZeGraphArgumentLayout::NCHW;
        } else if max_stride_val == strides[TENSOR_4D_STRIDE_H]
            && strides[TENSOR_4D_STRIDE_W] >= strides[TENSOR_4D_STRIDE_C]
        {
            return ZeGraphArgumentLayout::NHWC;
        }
    }
    ZeGraphArgumentLayout::Any
}

// elf_parser.cpp:659-682
fn get_network_layout(tensor: &TensorRef) -> ZeGraphArgumentLayout {
    // Packed-struct fields are copied out (no references into packed fields).
    let order = tensor.order;
    let strides: [u64; 9] = tensor.strides;
    let strides_size = tensor.strides_size as usize;

    if order != 0 {
        for (o, layout) in ORDER_TO_LAYOUT {
            if o == order {
                return layout;
            }
        }
    } else {
        if strides_size == 0 {
            return ZeGraphArgumentLayout::Any; // "Invalid pointer" (:667-670).
        }

        for (pattern, layout) in STRIDES_TO_LAYOUT {
            // std::equal(stride_begin, stride_end, itr.first.begin()):
            // compares strides_size elements against the 5-element pattern.
            // A stride list longer than the pattern can never match (the C++
            // would read past the pattern — treated as no-match here).
            if strides_size <= pattern.len() && strides[..strides_size] == pattern[..strides_size] {
                return layout;
            }
        }
    }

    ZeGraphArgumentLayout::Any
}

// elf_parser.cpp:684-694
fn get_device_layout(tensor: &TensorRef) -> ZeGraphArgumentLayout {
    let order = tensor.order;
    let strides: [u64; 9] = tensor.strides;
    let strides_size = tensor.strides_size as usize;

    if order != 0 {
        for (o, layout) in ORDER_TO_LAYOUT {
            if o == order {
                return layout;
            }
        }
    }

    compute_layout_from_stride(Some(&strides[..strides_size]))
}

// elf_parser.cpp:696-709
fn fill_device_properties(dev_tensor: &TensorRef, prop: &mut GraphArgumentProperties) {
    let dimensions: [u32; 8] = dev_tensor.dimensions;
    let dimensions_size = dev_tensor.dimensions_size as usize;
    let flags = dev_tensor.flags;

    for j in 0..ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8 {
        if j < dimensions_size {
            prop.dims[j] = dimensions[j];
        } else {
            prop.dims[j] = 1;
        }
    }
    prop.dims_count = dev_tensor.dimensions_size;
    prop.device_precision = get_tensor_precision(DType::from_u32(dev_tensor.data_type));
    prop.device_layout = get_device_layout(dev_tensor);
    prop.supports_dynamic_strides = flags & TENSOR_REF_FLAG_DYNAMIC_STRIDES_SUPPORT != 0;
}

// elf_parser.cpp:711-715
fn fill_network_properties(net_tensor: &TensorRef, prop: &mut GraphArgumentProperties) {
    let name: [u8; 256] = net_tensor.name;
    copy_bytes(&mut prop.name, &name);
    prop.network_precision = get_tensor_precision(DType::from_u32(net_tensor.data_type));
    prop.network_layout = get_network_layout(net_tensor);
}

// elf_parser.cpp:717-734
fn fill_ov_node_properties(node: &OvNode, prop: &mut GraphArgumentProperties) {
    copy_bytes(&mut prop.debug_friendly_name, &node.friendly_name);

    let mut tensor_names_count = node.tensor_names_count;
    if tensor_names_count > ZE_MAX_GRAPH_TENSOR_NAMES_SIZE as u32 {
        tensor_names_count = ZE_MAX_GRAPH_TENSOR_NAMES_SIZE as u32;
    }
    // The OVNode array only has MAX_METADATA_IO (32) slots; the C++ would read
    // out of bounds for counts in 33..=128 — clamped here.
    tensor_names_count = tensor_names_count.min(MAX_METADATA_IO as u32);

    for i in 0..tensor_names_count as usize {
        copy_bytes(&mut prop.associated_tensor_names[i], &node.tensor_names[i]);
    }
    prop.associated_tensor_names_count = tensor_names_count;
}

// elf_parser.cpp:736-779
fn get_argument_properties(
    metadata: &NetworkMetadata,
    props: &mut Vec<GraphArgumentProperties>,
) -> bool {
    props.reserve(metadata.m_in_tensor_descriptors.len() + metadata.m_out_tensor_descriptors.len());

    for i in 0..metadata.m_in_tensor_descriptors.len() {
        let mut prop = GraphArgumentProperties::default();
        prop.type_ = ZeGraphArgumentType::Input;

        prop.quant_reverse_scale = 1.0;
        prop.quant_zero_point = 0;

        if metadata.m_in_tensor_descriptors.len() > i {
            fill_device_properties(&metadata.m_in_tensor_descriptors[i], &mut prop);
        }

        if metadata.m_net_inputs.len() > i {
            fill_network_properties(&metadata.m_net_inputs[i], &mut prop);
        }

        if metadata.m_ov_parameters.len() > i {
            fill_ov_node_properties(&metadata.m_ov_parameters[i], &mut prop);
        }

        props.push(prop);
    }

    for i in 0..metadata.m_out_tensor_descriptors.len() {
        let mut prop = GraphArgumentProperties::default();
        prop.type_ = ZeGraphArgumentType::Output;

        prop.quant_reverse_scale = 0.0;
        prop.quant_zero_point = 0;

        if metadata.m_out_tensor_descriptors.len() > i {
            fill_device_properties(&metadata.m_out_tensor_descriptors[i], &mut prop);
        }

        if metadata.m_net_outputs.len() > i {
            fill_network_properties(&metadata.m_net_outputs[i], &mut prop);
        }

        if metadata.m_ov_results.len() > i {
            fill_ov_node_properties(&metadata.m_ov_results[i], &mut prop);
        }

        props.push(prop);
    }

    true
}

// elf_parser.cpp:781-800
const TO_METADATA_TYPE: [(OVNodeType, ZeGraphMetadataType); 18] = [
    (OVNodeType::Undefined, ZeGraphMetadataType::Undefined),
    (OVNodeType::Dynamic, ZeGraphMetadataType::Dynamic),
    (OVNodeType::Boolean, ZeGraphMetadataType::Boolean),
    (OVNodeType::Bf16, ZeGraphMetadataType::Bf16),
    (OVNodeType::F16, ZeGraphMetadataType::F16),
    (OVNodeType::F32, ZeGraphMetadataType::F32),
    (OVNodeType::F64, ZeGraphMetadataType::F64),
    (OVNodeType::I4, ZeGraphMetadataType::I4),
    (OVNodeType::I8, ZeGraphMetadataType::I8),
    (OVNodeType::I16, ZeGraphMetadataType::I16),
    (OVNodeType::I32, ZeGraphMetadataType::I32),
    (OVNodeType::I64, ZeGraphMetadataType::I64),
    (OVNodeType::U1, ZeGraphMetadataType::U1),
    (OVNodeType::U4, ZeGraphMetadataType::U4),
    (OVNodeType::U8, ZeGraphMetadataType::U8),
    (OVNodeType::U16, ZeGraphMetadataType::U16),
    (OVNodeType::U32, ZeGraphMetadataType::U32),
    (OVNodeType::U64, ZeGraphMetadataType::U64),
];

// elf_parser.cpp:802-873
fn get_argument_metadata(
    metadata: &NetworkMetadata,
    args: &mut Vec<ZeGraphArgumentMetadata>,
) -> bool {
    args.reserve(metadata.m_net_inputs.len() + metadata.m_net_outputs.len());

    // The convert lambda (:806-844).
    fn convert(
        node: &OvNode,
        type_: ZeGraphArgumentType,
        arg: &mut ZeGraphArgumentMetadata,
    ) -> bool {
        arg.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA;
        arg.type_ = type_;

        copy_bytes(&mut arg.friendly_name, &node.friendly_name);

        let node_type = OVNodeType::from_u32(node.node_type);
        for (ov_type, metadata_type) in TO_METADATA_TYPE {
            if ov_type == node_type {
                arg.data_type = metadata_type;
                break;
            }
        }

        if node.shape_size > ZE_MAX_GRAPH_TENSOR_REF_DIMS as u32 {
            // "Tensor shape size exceeds the Graph Extension limits" (:821-826).
            return false;
        }
        let shape_size = node.shape_size as usize;
        let shape: [u64; 8] = node.shape;
        arg.shape[..shape_size].copy_from_slice(&shape[..shape_size]);
        arg.shape_size = node.shape_size;

        if node.tensor_names_count > ZE_MAX_GRAPH_TENSOR_NAMES_SIZE as u32 {
            // "Tensor names count exceeds the Graph Extension limits" (:830-835).
            return false;
        }

        // Same OVNode array clamp as fill_ov_node_properties.
        let count = (node.tensor_names_count as usize).min(MAX_METADATA_IO);
        for i in 0..count {
            copy_bytes(&mut arg.tensor_names[i], &node.tensor_names[i]);
        }
        arg.tensor_names_count = count as u32;
        copy_bytes(&mut arg.input_name, &node.input_name);

        true
    }

    for i in 0..metadata.m_net_inputs.len() {
        if i >= metadata.m_ov_parameters.len() {
            args.push(ZeGraphArgumentMetadata::default());
            continue;
        }

        let mut arg = ZeGraphArgumentMetadata::default();
        if !convert(
            &metadata.m_ov_parameters[i],
            ZeGraphArgumentType::Input,
            &mut arg,
        ) {
            return false;
        }

        args.push(arg);
    }

    for i in 0..metadata.m_net_outputs.len() {
        if i >= metadata.m_ov_results.len() {
            args.push(ZeGraphArgumentMetadata::default());
            continue;
        }

        let mut arg = ZeGraphArgumentMetadata::default();
        if !convert(
            &metadata.m_ov_results[i],
            ZeGraphArgumentType::Output,
            &mut arg,
        ) {
            return false;
        }

        args.push(arg);
    }

    true
}

// ---------------------------------------------------------------------------
// ElfParser (elf_parser.cpp:331-1196, elf_parser.hpp:69-141).
// ---------------------------------------------------------------------------

pub struct ElfParser {
    ctx: Arc<VpuDeviceContext>,
    buffer_manager: Arc<DriverBufferManager>,
    access_manager: DriverAccessManager,
    hpi_manager: HostParsedInferenceManager,
    inference_id: u64,
    blob_name: String,
}

impl ElfParser {
    // elf_parser.cpp:331-342
    pub fn new(
        ctx: Arc<VpuDeviceContext>,
        buffer: Arc<DriverBufferManager>,
        access: DriverAccessManager,
        hpi: Arc<dyn HostParsedInference>,
    ) -> Result<ElfParser, ElfParserError> {
        let mut inference_id = 0u64;
        if !ctx.get_unique_inference_id(&mut inference_id) {
            return Err(ElfParserError::ze(
                ZeResult::ErrorUnknown,
                "getUniqueInferenceId failed",
            ));
        }
        Ok(ElfParser {
            hpi_manager: HostParsedInferenceManager::new(hpi, buffer.clone()),
            ctx,
            buffer_manager: buffer,
            access_manager: access,
            inference_id,
            blob_name: String::new(),
        })
    }

    // elf_parser.cpp:352-361
    pub fn check_magic(blob: Option<&BlobContainer>) -> bool {
        let Some(blob) = blob else {
            return false;
        };
        if blob.ptr() == 0 {
            return false;
        }
        if blob.size() == 0 {
            return false;
        }

        // elf::utils::checkELFMagic.
        blob.bytes()[..4] == ELF_MAGIC
    }

    // elf_parser.cpp:520-533. Graph::initialize's nullptr check (graph.cpp:840)
    // is folded into the Err for the None case. Returns the parser unwrapped
    // (Graph::initialize still needs &mut for parse() before sharing it).
    pub fn get_elf_parser(
        ctx: &Arc<VpuDeviceContext>,
        blob: &Arc<BlobContainer>,
        log_buffer: &mut String,
        factory: &HostParsedInferenceFactory,
    ) -> Result<ElfParser, ElfParserError> {
        let buffer_manager = Arc::new(DriverBufferManager::new(ctx.clone()));
        let access_manager = DriverAccessManager::new(blob.clone(), buffer_manager.clone());
        let hpi = create_host_parsed_inference(
            ctx.as_ref(),
            &buffer_manager,
            &access_manager,
            log_buffer,
            factory,
        )?;
        if let Some(hpi) = hpi {
            let parser = ElfParser::new(ctx.clone(), buffer_manager, access_manager, hpi)?;
            return Ok(parser);
        }

        Err(ElfParserError::ze(
            ZeResult::ErrorInvalidArgument,
            "Failed to get parser",
        ))
    }

    // elf_parser.cpp:875-889
    fn get_profiling_size(&self) -> Result<u32, ElfParserError> {
        let prof_buffers = self.hpi_manager.head().get_prof_buffers();

        if prof_buffers.is_empty() {
            Ok(0)
        } else if prof_buffers.len() == 1 {
            Ok(prof_buffers[0].size() as u32)
        } else {
            // "Multiple profiling tensors are not supported" (:883-885).
            Err(ElfParserError::ze(
                ZeResult::ErrorInvalidArgument,
                "Multiple profiling tensors are not supported",
            ))
        }
    }

    // elf_parser.cpp:891-895
    pub fn find_buffer(&self, ptr: usize) -> Option<Arc<VpuBufferObject>> {
        self.buffer_manager.find_buffer(ptr)
    }

    // elf_parser.cpp:897-900
    pub fn get_shared_scratch_size(&self) -> HashMap<BoType, usize> {
        self.buffer_manager.shared_scratch_size()
    }

    // elf_parser.cpp:910-960
    pub fn update_shared_scratch_buffers(
        &self,
        cmd_hpi: &Arc<dyn HostParsedInference>,
        scratch_buffers: &HashMap<BoType, Arc<VpuBufferObject>>,
    ) -> Result<(), ElfParserError> {
        let mut buffers: Vec<DeviceBuffer> = Vec::new();

        // Scratch buffers are not tracked by the DriverBufferManager. They are
        // VPU-only allocations (no CPU mapping), so the CPU pointer is null
        // and the size is set to 0 to exclude from tracked-buffer validation
        // logic (:925-930).
        for s in self.buffer_manager.scratch_slices() {
            let base_vpu_addr = scratch_buffers
                .get(&s.type_)
                .expect("scratch buffer for collected slice") // std::map::at
                .get_vpu_addr();
            buffers.push(DeviceBuffer::new(
                std::ptr::null_mut(),
                base_vpu_addr + s.offset,
                0,
            ));
        }

        // The C++ catch chain (:950-958) converts every failure into
        // ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY.
        cmd_hpi.update_shared_scratch_buffers(buffers).map_err(|e| {
            ElfParserError::ze(
                ZeResult::ErrorOutOfHostMemory,
                format!("Failed to update shared scratch buffers: {}", e.message),
            )
        })
    }

    // elf_parser.cpp:962-1050
    pub fn apply_input_outputs(
        &self,
        cmd_hpi: &Arc<dyn HostParsedInference>,
        input_ptrs: &[usize],
        output_ptrs: &[usize],
        input_strides: &ArgumentStridesMap,
        output_strides: &ArgumentStridesMap,
        profiling_query: Option<&GraphProfilingQuery>,
        bos: &mut Vec<Arc<VpuBufferObject>>,
    ) -> bool {
        // getDeviceBuffers lambda (:969-992).
        let get_device_buffers = |ptrs: &[usize],
                                  buffers: &mut Vec<DeviceBuffer>,
                                  bos: &mut Vec<Arc<VpuBufferObject>>|
         -> bool {
            buffers.reserve(ptrs.len());

            if ptrs.len() != buffers.len() {
                eprintln!("ZDEBUG: get_device_buffers len mismatch: {} ptrs vs {} buffers", ptrs.len(), buffers.len());
                return false;
            }

            for i in 0..ptrs.len() {
                let Some(bo) = self.ctx.find_buffer_object(ptrs[i] as *const c_void) else {
                    eprintln!("ZDEBUG: user buffer not found: {:#x}", ptrs[i]);
                    return false; // "Failed to find a user buffer" (:979-981).
                };

                bos.push(bo.clone());

                let vpu_addr = bo_vpu_addr_at(&bo, ptrs[i]);
                buffers[i] = DeviceBuffer::new(ptrs[i] as *mut u8, vpu_addr, 0);
            }

            true
        };

        let mut input_device_buffers = cmd_hpi.get_input_buffers();
        if !get_device_buffers(input_ptrs, &mut input_device_buffers, bos) {
            return false;
        }

        let mut output_device_buffers = cmd_hpi.get_output_buffers();
        if !get_device_buffers(output_ptrs, &mut output_device_buffers, bos) {
            return false;
        }

        for (i, strides) in input_strides {
            input_device_buffers[*i as usize].set_user_strides(*strides);
        }
        for (i, strides) in output_strides {
            output_device_buffers[*i as usize].set_user_strides(*strides);
        }

        let mut profiling_device_buffers = Vec::new();
        if let Some(profiling_query) = profiling_query {
            let profiling_bo = profiling_query.get_bo();
            let profiling_mem_ptr = profiling_query.get_query_ptr();

            if profiling_mem_ptr == 0 || profiling_bo.is_none() {
                return false;
            }

            profiling_device_buffers.push(DeviceBuffer::new(
                profiling_mem_ptr as *mut u8,
                bo_vpu_addr_at(profiling_bo.as_ref().unwrap(), profiling_mem_ptr),
                profiling_query.get_size() as usize,
            ));
            bos.push(profiling_bo.unwrap());
        }

        // The catch chain (:1034-1048) catches RelocError / LogicError /
        // std::exception / ... and returns false.
        match cmd_hpi.apply_input_output(
            input_device_buffers,
            output_device_buffers,
            profiling_device_buffers,
        ) {
            Ok(()) => true,
            Err(err) => {
                eprintln!("ZDEBUG: apply_input_output error: {err:?}");
                false
            }
        }
    }

    // elf_parser.cpp:1052-1104 (createInferenceExecuteCommand) + the
    // VPUInferenceExecute::create call (inference_execute.cpp:68-103).
    // shared_from_this() becomes self: &Arc<Self>.
    pub fn create_inference_execute_command(
        self: &Arc<Self>,
        input_ptrs: &[usize],
        output_ptrs: &[usize],
        input_strides: &ArgumentStridesMap,
        output_strides: &ArgumentStridesMap,
        profiling_query: Option<&GraphProfilingQuery>,
        optimize_for_dynamic_shapes: bool,
    ) -> Option<Arc<VpuInferenceExecute>> {
        eprintln!("ZDEBUG: create_inference_execute_command entry");
        let cmd_hpi = self.hpi_manager.acquire()?; // ZDEBUG
        // "Failed to acquire HostParsedInference" (:1060-1063) — None above.

        let mut bos: Vec<Arc<VpuBufferObject>> = Vec::new();
        let hpi_buffer = cmd_hpi.get_parsed_inference();
        let bo = match self.find_buffer(hpi_buffer.cpu_addr() as usize) {
            Some(b) => b,
            None => {
                eprintln!("ZDEBUG: hpi_buffer not found: {:?}", hpi_buffer.cpu_addr());
                return None;
            }
        };
        bos.push(bo);

        for buffer in cmd_hpi.get_allocated_buffers() {
            // Skip buffers that are not yet allocated, including shared
            // scratch buffers. Shared scratch regions are assigned later
            // during submission (:1074-1079).
            if buffer.size() == 0 {
                continue;
            }

            let bo = match self.find_buffer(buffer.cpu_addr() as usize) {
                Some(b) => b,
                None => {
                    eprintln!("ZDEBUG: allocated buffer not found: {:?} size {}", buffer.cpu_addr(), buffer.size());
                    return None;
                }
            };
            bos.push(bo);
        }

        let input_c: Vec<*const c_void> = input_ptrs.iter().map(|&p| p as *const c_void).collect();
        let output_c: Vec<*const c_void> =
            output_ptrs.iter().map(|&p| p as *const c_void).collect();

        // inference_execute.cpp:68-103 create — applyInputOutputs then ctor.
        VpuInferenceExecute::create(
            self.clone(),
            &cmd_hpi,
            &input_c,
            &output_c,
            input_strides,
            output_strides,
            profiling_query.cloned(),
            self.inference_id,
            &bos,
            optimize_for_dynamic_shapes,
        )
    }

    // elf_parser.cpp:1106-1132
    pub fn parse(
        &mut self,
    ) -> Result<
        (
            Vec<GraphArgumentProperties>,
            Vec<ZeGraphArgumentMetadata>,
            u32,
        ),
        ElfParserError,
    > {
        let metadata = self.hpi_manager.head().get_metadata();
        let Some(metadata) = metadata else {
            return Err(ElfParserError::ze(
                ZeResult::ErrorInvalidArgument,
                "Failed to get metadata",
            ));
        };

        let mut argument_properties = Vec::new();
        if !get_argument_properties(&metadata, &mut argument_properties) {
            return Err(ElfParserError::ze(
                ZeResult::ErrorInvalidArgument,
                "Failed to get argument properties",
            ));
        }

        let mut argument_metadata = Vec::new();
        if !get_argument_metadata(&metadata, &mut argument_metadata) {
            return Err(ElfParserError::ze(
                ZeResult::ErrorInvalidArgument,
                "Failed to get argument metadata",
            ));
        }

        let profiling_output_size = self.get_profiling_size()?;

        self.blob_name = cstr_to_string(&metadata.m_identification.blob_name);
        Ok((
            argument_properties,
            argument_metadata,
            profiling_output_size,
        ))
    }

    // elf_parser.cpp:1134-1143
    pub fn initialize(&self) -> Result<(), ElfParserError> {
        self.hpi_manager.load()
    }

    // elf_parser.cpp:1145-1151 — no initialize command for elf, an empty
    // command would be returned and ignored; the Rust port makes the
    // no-command explicit.
    pub fn allocate_init_command(&self) -> Result<(), ElfParserError> {
        self.initialize()
    }

    /// elf_parser.cpp:1168-1198 validateCompatibilityString — builds the
    /// elf::DeviceDescriptor from the hw info and delegates to
    /// elf::checkCompatibilityString (vpux_hpi translation).
    pub fn validate_compatibility_string(
        compatibility_string: &str,
        hw_info: &crate::vpu::hw_info::VpuHwInfo,
    ) -> bool {
        let mut dev_desc = DeviceDescriptor::default();
        dev_desc.size = std::mem::size_of::<DeviceDescriptor>() as u64;
        dev_desc.device_id = hw_info.device_id;
        dev_desc.revision = hw_info.device_revision;
        dev_desc.tile_count = hw_info.tile_config.count_ones();

        let nn_version = to_version(hw_info.fw_mapped_inference_version);
        crate::vpux_hpi::check_compatibility_string(
            &dev_desc,
            compatibility_string,
            Some(nn_version),
        )
        .is_ok()
    }

    // elf_parser.hpp:128
    pub fn get_blob_name(&self) -> &str {
        &self.blob_name
    }

    /// Access to the HPI manager head (graph.cpp:860-866 parserInitialize is
    /// load(); this exposes the parsed inference for diagnostics).
    pub fn hpi_head(&self) -> Arc<dyn HostParsedInference> {
        self.hpi_manager.head()
    }
}

/// The L0::ElfParser surface VPUInferenceExecute calls
/// (inference_execute.hpp:88-128), implemented by the translated ElfParser.
impl CommandElfParser for ElfParser {
    /// elf_parser.hpp:118-127 applyInputOutputs.
    fn apply_input_outputs(
        &self,
        hpi: &Arc<dyn HostParsedInference>,
        inputs: &[*const c_void],
        outputs: &[*const c_void],
        input_strides: &ArgumentStridesMap,
        output_strides: &ArgumentStridesMap,
        profiling_query: Option<&GraphProfilingQuery>,
        user_bos: &mut Vec<Arc<VpuBufferObject>>,
    ) -> bool {
        let input_ptrs: Vec<usize> = inputs.iter().map(|p| *p as usize).collect();
        let output_ptrs: Vec<usize> = outputs.iter().map(|p| *p as usize).collect();
        ElfParser::apply_input_outputs(
            self,
            hpi,
            &input_ptrs,
            &output_ptrs,
            input_strides,
            output_strides,
            profiling_query,
            user_bos,
        )
    }

    /// elf_parser.hpp:88 getSharedScratchSize (owned copy; the C++ returns a
    /// const reference to the parser's map).
    fn get_shared_scratch_size(&self) -> HashMap<BoType, usize> {
        ElfParser::get_shared_scratch_size(self)
    }

    /// elf_parser.hpp:114-117 updateSharedScratchBuffers.
    fn update_shared_scratch_buffers(
        &self,
        hpi: &Arc<dyn HostParsedInference>,
        scratch_buffers: &HashMap<BoType, Arc<VpuBufferObject>>,
    ) {
        // The C++ swallows the DriverError thrown on failure here.
        let _ = ElfParser::update_shared_scratch_buffers(self, hpi, scratch_buffers);
    }

    /// elf_parser.hpp:128 getBlobName.
    fn get_blob_name(&self) -> &str {
        ElfParser::get_blob_name(self)
    }
}

// elf_parser.cpp:344-350 — the destructor prunes the scratch cache for every
// collected shared-scratch range.
impl Drop for ElfParser {
    fn drop(&mut self) {
        for (type_, size) in self.get_shared_scratch_size() {
            self.ctx.scratch_cache_prune_type(size, type_);
        }
    }
}

// ---------------------------------------------------------------------------
// Graph glue (graph.cpp:803-877 + getBlobContainerNative :702-738).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeGraphFormat {
    Native,
    NGraphLite,
}

/// ze_graph_desc_2_t subset: pInput/inputSize folded into an owned Vec.
pub struct GraphDesc {
    pub format: ZeGraphFormat,
    pub flags: u32,
    pub input: Vec<u8>,
}

pub struct Graph {
    ctx: Arc<VpuDeviceContext>,
    desc: GraphDesc,
    blob: Option<Arc<BlobContainer>>,
    parser: Option<Arc<ElfParser>>,
    argument_properties: Vec<GraphArgumentProperties>,
    argument_metadata: Vec<ZeGraphArgumentMetadata>,
    profiling_output_size: u32,
    /// nullptr placeholders (graph.cpp:847-853); 0 == null.
    input_args: Vec<usize>,
    output_args: Vec<usize>,
    input_strides: ArgumentStridesMap,
    output_strides: ArgumentStridesMap,
    prop_flags: u32,
}

impl Graph {
    pub fn new(ctx: Arc<VpuDeviceContext>, desc: GraphDesc) -> Graph {
        Graph {
            ctx,
            desc,
            blob: None,
            parser: None,
            argument_properties: Vec::new(),
            argument_metadata: Vec::new(),
            profiling_output_size: 0,
            input_args: Vec::new(),
            output_args: Vec::new(),
            input_strides: ArgumentStridesMap::new(),
            output_strides: ArgumentStridesMap::new(),
            prop_flags: 0,
        }
    }

    // graph.cpp:702-738 (getBlobContainerNative). The persistent-import
    // branches need user-pointer BO wrapping, which the KMD path cannot do —
    // they fall through to the plain container, as the driver does when the
    // import fails.
    fn get_blob_container_native(&mut self) -> Arc<BlobContainer> {
        self.prop_flags |= ZE_GRAPH_PROPERTIES_FLAG_PRE_COMPILED;
        if self.desc.flags & ZE_GRAPH_FLAG_INPUT_GRAPH_PERSISTENT != 0 {
            // Check if buffer is allocated in NPU address space (:705-715).
            if let Some(bo) = self
                .ctx
                .find_buffer_object(self.desc.input.as_ptr() as *const c_void)
            {
                return Arc::new(BlobContainer::with_npu_buffer(
                    std::mem::take(&mut self.desc.input),
                    bo,
                ));
            }
            // Try to create buffer from user ptr (:716-727).
            if let Some(bo) = self.ctx.create_untracked_buffer_object_from_user_ptr(
                self.desc.input.as_ptr() as *mut c_void,
                self.desc.input.len(),
                true,
            ) {
                return Arc::new(BlobContainer::with_npu_buffer(
                    std::mem::take(&mut self.desc.input),
                    bo,
                ));
            }
        }
        // Fallback: the container borrows the user pointer (:728-737); the
        // Rust model owns a copy of the bytes instead.
        Arc::new(BlobContainer::new_borrowed(std::mem::take(
            &mut self.desc.input,
        )))
    }

    // graph.cpp:803-858
    pub fn initialize(
        &mut self,
        log: &mut String,
        factory: &HostParsedInferenceFactory,
    ) -> Result<(), ElfParserError> {
        // L0_THROW_WHEN(desc.pInput == nullptr / inputSize == 0) — the owned
        // Vec folds both into the empty check (:804-807).
        if self.desc.input.is_empty() {
            return Err(ElfParserError::ze(
                ZeResult::ErrorInvalidSize,
                "Invalid input pointer / size",
            ));
        }

        match self.desc.format {
            ZeGraphFormat::Native => {
                self.blob = Some(self.get_blob_container_native());
            }
            ZeGraphFormat::NGraphLite => {
                // The NGraphLite compiler path is not translated (zeolite
                // consumes native blobs); mirror the invalid-format throw.
                log.push_str("[NPU_DRV] Graph desc (ze_graph_desc_2_t) format invalid.\n");
                return Err(ElfParserError::ze(
                    ZeResult::ErrorInvalidArgument,
                    "Graph desc (ze_graph_desc_2_t) format invalid.",
                ));
            }
        }

        let blob = self.blob.as_ref().unwrap();
        if !ElfParser::check_magic(Some(blob)) {
            log.push_str("[NPU_DRV] Failed to recognize native binary format\n");
            return Err(ElfParserError::ze(
                ZeResult::ErrorInvalidNativeBinary,
                "Failed to recognize blob format",
            ));
        }

        if !blob.has_backing_store() {
            self.prop_flags |= ZE_GRAPH_PROPERTIES_FLAG_NO_STANDARD_ALLOCATION;
        }

        let mut parser = ElfParser::get_elf_parser(&self.ctx, blob, log, factory)?;

        let (props, metadata, profiling_output_size) = parser.parse().map_err(|_| {
            ElfParserError::ze(ZeResult::ErrorInvalidArgument, "Failed to parse blob")
        })?;
        self.argument_properties = props;
        self.argument_metadata = metadata;
        self.profiling_output_size = profiling_output_size;

        for prop in &self.argument_properties {
            if prop.type_ == ZeGraphArgumentType::Input {
                self.input_args.push(0);
            } else {
                self.output_args.push(0);
            }
        }

        if self.profiling_output_size > 0 {
            self.prop_flags |= ZE_GRAPH_PROPERTIES_FLAG_PROFILING_ENABLED;
        }

        self.parser = Some(Arc::new(parser));
        Ok(())
    }

    // graph.cpp:860-862
    pub fn parser_initialize(&mut self) -> Result<(), ElfParserError> {
        self.parser.as_ref().expect("parser").initialize()
    }

    // graph.cpp:868-877 (allocateGraphExecuteCommand ->
    // parser->allocateExecuteCommand -> createInferenceExecuteCommand).
    pub fn allocate_graph_execute_command(
        &mut self,
        profiling_query: Option<&GraphProfilingQuery>,
    ) -> Option<Arc<VpuInferenceExecute>> {
        self.parser
            .as_ref()
            .expect("parser")
            .create_inference_execute_command(
                &self.input_args,
                &self.output_args,
                &self.input_strides,
                &self.output_strides,
                profiling_query,
                self.desc.flags & ZE_GRAPH_FLAG_OPTIMIZE_FOR_DYNAMIC_SHAPES != 0,
            )
    }

    /// IGraph::setArgumentProperties (graph.cpp) — zeGraphSetArgumentProperties
    /// stores the user pointers in inputArgs/outputArgs before execution.
    pub fn set_argument_property(&mut self, index: u32, ptr: usize) {
        let num_inputs = self.input_args.len() as u32;
        if index < num_inputs {
            self.input_args[index as usize] = ptr;
        } else if (index - num_inputs) < self.output_args.len() as u32 {
            self.output_args[(index - num_inputs) as usize] = ptr;
        }
    }

    pub fn prop_flags(&self) -> u32 {
        self.prop_flags
    }
    pub fn profiling_output_size(&self) -> u32 {
        self.profiling_output_size
    }
    pub fn argument_properties(&self) -> &[GraphArgumentProperties] {
        &self.argument_properties
    }
    pub fn parser(&self) -> Option<&Arc<ElfParser>> {
        self.parser.as_ref()
    }
}

// ---------------------------------------------------------------------------
// Tests for the pure functions.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::{SHF_ALLOC, SHF_EXECINSTR, VPU_SHF_PROC_DMA, VPU_SHF_PROC_SHAVE};
    use crate::vpux_loader::SHARABLE_BUFFER_ENABLED;
    use crate::workload::TensorRef;

    // elf_parser.cpp:539-590
    #[test]
    fn tensor_precision_mapping() {
        assert_eq!(
            get_tensor_precision(DType::NotSet),
            ZeGraphArgumentPrecision::Unknown
        );
        assert_eq!(
            get_tensor_precision(DType::Fp64),
            ZeGraphArgumentPrecision::Fp64
        );
        assert_eq!(
            get_tensor_precision(DType::Fp32),
            ZeGraphArgumentPrecision::Fp32
        );
        assert_eq!(
            get_tensor_precision(DType::Fp16),
            ZeGraphArgumentPrecision::Fp16
        );
        assert_eq!(
            get_tensor_precision(DType::F8E4M3Fn),
            ZeGraphArgumentPrecision::Fp8E4M3
        );
        assert_eq!(
            get_tensor_precision(DType::F8E5M2),
            ZeGraphArgumentPrecision::Fp8E5M2
        );
        assert_eq!(
            get_tensor_precision(DType::F8E8M0),
            ZeGraphArgumentPrecision::Fp8E8M0
        );
        assert_eq!(
            get_tensor_precision(DType::U64),
            ZeGraphArgumentPrecision::Uint64
        );
        assert_eq!(
            get_tensor_precision(DType::U32),
            ZeGraphArgumentPrecision::Uint32
        );
        assert_eq!(
            get_tensor_precision(DType::U16),
            ZeGraphArgumentPrecision::Uint16
        );
        assert_eq!(
            get_tensor_precision(DType::U8),
            ZeGraphArgumentPrecision::Uint8
        );
        assert_eq!(
            get_tensor_precision(DType::U4),
            ZeGraphArgumentPrecision::Uint4
        );
        // I2X maps to UINT2 (:565-566).
        assert_eq!(
            get_tensor_precision(DType::I2X),
            ZeGraphArgumentPrecision::Uint2
        );
        assert_eq!(
            get_tensor_precision(DType::I64),
            ZeGraphArgumentPrecision::Int64
        );
        assert_eq!(
            get_tensor_precision(DType::I32),
            ZeGraphArgumentPrecision::Int32
        );
        assert_eq!(
            get_tensor_precision(DType::I16),
            ZeGraphArgumentPrecision::Int16
        );
        assert_eq!(
            get_tensor_precision(DType::I8),
            ZeGraphArgumentPrecision::Int8
        );
        assert_eq!(
            get_tensor_precision(DType::I4),
            ZeGraphArgumentPrecision::Int4
        );
        assert_eq!(
            get_tensor_precision(DType::I2),
            ZeGraphArgumentPrecision::Int2
        );
        assert_eq!(
            get_tensor_precision(DType::Bin),
            ZeGraphArgumentPrecision::Bin
        );
        assert_eq!(
            get_tensor_precision(DType::Bfp16),
            ZeGraphArgumentPrecision::Bf16
        );
        // I4X maps to NF4 (:583-584).
        assert_eq!(
            get_tensor_precision(DType::I4X),
            ZeGraphArgumentPrecision::Nf4
        );
        assert_eq!(
            get_tensor_precision(DType::F4E2M1),
            ZeGraphArgumentPrecision::Fp4E2M1
        );
        // DType_LOG hits the default arm (:587-588).
        assert_eq!(
            get_tensor_precision(DType::Log),
            ZeGraphArgumentPrecision::Unknown
        );
    }

    // elf_parser.cpp:613-657
    #[test]
    fn layout_from_strides() {
        // nullptr strides (:618-621).
        assert_eq!(compute_layout_from_stride(None), ZeGraphArgumentLayout::Any);

        // 5D: max stride at index 2 -> NCDHW (:626-638).
        assert_eq!(
            compute_layout_from_stride(Some(&[1, 2, 64, 32, 4, 8])),
            ZeGraphArgumentLayout::NCDHW
        );
        // 5D: max stride at index 3 -> NDHWC.
        assert_eq!(
            compute_layout_from_stride(Some(&[1, 2, 4, 64, 32, 8])),
            ZeGraphArgumentLayout::NDHWC
        );
        // 5D: max stride at index 4 -> Any.
        assert_eq!(
            compute_layout_from_stride(Some(&[1, 2, 4, 32, 64, 8])),
            ZeGraphArgumentLayout::Any
        );

        // 4D: NCHW (:639-654).
        assert_eq!(
            compute_layout_from_stride(Some(&[1, 2, 24, 6, 1])),
            ZeGraphArgumentLayout::NCHW
        );
        // 4D: NHWC (max at H, W >= C).
        assert_eq!(
            compute_layout_from_stride(Some(&[1, 8, 6, 24, 8])),
            ZeGraphArgumentLayout::NHWC
        );
        // 4D: max at H but W < C -> Any.
        assert_eq!(
            compute_layout_from_stride(Some(&[1, 2, 6, 24, 1])),
            ZeGraphArgumentLayout::Any
        );
        // Other ranks -> Any.
        assert_eq!(
            compute_layout_from_stride(Some(&[1, 2, 3])),
            ZeGraphArgumentLayout::Any
        );
        assert_eq!(
            compute_layout_from_stride(Some(&[])),
            ZeGraphArgumentLayout::Any
        );
    }

    // elf_parser.cpp:659-694
    #[test]
    fn network_and_device_layout() {
        let mut t = TensorRef::new_1d("x", 4, crate::workload::DTYPE_FP32);

        // order != 0 wins in both network and device layout.
        t.order = 0x1234;
        assert_eq!(get_network_layout(&t), ZeGraphArgumentLayout::NCHW);
        assert_eq!(get_device_layout(&t), ZeGraphArgumentLayout::NCHW);
        // Unknown order -> network: Any; device: stride fallback.
        t.order = 0x999;
        assert_eq!(get_network_layout(&t), ZeGraphArgumentLayout::Any);

        // order == 0: network layout matches the DIM_* stride patterns
        // (:666-679); [N,C,H,W] strides.
        t.order = 0;
        t.strides = [DIM_N, DIM_C, DIM_H, DIM_W, 0, 0, 0, 0, 0];
        t.strides_size = 4;
        assert_eq!(get_network_layout(&t), ZeGraphArgumentLayout::NCHW);
        // [N,H,W,C] strides.
        t.strides = [DIM_N, DIM_H, DIM_W, DIM_C, 0, 0, 0, 0, 0];
        assert_eq!(get_network_layout(&t), ZeGraphArgumentLayout::NHWC);

        // device layout with order 0 falls back to computeLayoutFromStride
        // (:693): [1,2,24,6,1] -> NCHW.
        t.strides = [1, 2, 24, 6, 1, 0, 0, 0, 0];
        t.strides_size = 5;
        assert_eq!(get_device_layout(&t), ZeGraphArgumentLayout::NCHW);

        // strides_size == 0 with order 0 -> Any (:667-670).
        t.strides_size = 0;
        assert_eq!(get_network_layout(&t), ZeGraphArgumentLayout::Any);
    }

    // elf_parser.cpp:74-82
    #[test]
    fn buffer_type_from_section_flags() {
        assert_eq!(
            DriverBufferManager::get_buffer_type(SHF_EXECINSTR),
            BoType::WRITE_COMBINE_FW
        );
        assert_eq!(
            DriverBufferManager::get_buffer_type(VPU_SHF_PROC_SHAVE),
            BoType::WRITE_COMBINE_SHAVE
        );
        assert_eq!(
            DriverBufferManager::get_buffer_type(VPU_SHF_PROC_DMA),
            BoType::WRITE_COMBINE_DMA
        );
        assert_eq!(
            DriverBufferManager::get_buffer_type(SHF_ALLOC),
            BoType::WRITE_COMBINE_DMA
        );
        assert_eq!(
            DriverBufferManager::get_buffer_type(0),
            BoType::WRITE_COMBINE_DMA
        );
        // SHF_EXECINSTR has priority over VPU_SHF_PROC_SHAVE (:75-79).
        assert_eq!(
            DriverBufferManager::get_buffer_type(SHF_EXECINSTR | VPU_SHF_PROC_SHAVE),
            BoType::WRITE_COMBINE_FW
        );
        // convertToUnmappable roundtrip for the scratch path (:119).
        assert_eq!(
            VpuBufferObject::convert_to_unmappable(BoType::WRITE_COMBINE_DMA),
            BoType::WRITE_COMBINE_DMA_UNMAPPABLE
        );
    }

    // elf_parser.cpp:108-136 — the sharable-scratch gate conditions.
    #[test]
    fn sharable_scratch_gate() {
        // isSharable lives above the proc flag bits (buffer_specs.hpp:15).
        let base = BufferSpecs::new(64, 4096, VPU_SHF_PROC_DMA | SHF_ALLOC);
        assert!(!base.is_sharable());
        let sharable = BufferSpecs::new(64, 4096, VPU_SHF_PROC_DMA | SHARABLE_BUFFER_ENABLED);
        assert!(sharable.is_sharable());

        // Only DMA/SHAVE ranges take the scratch path (:108-109): a sharable
        // FW-range request (EXECINSTR) must NOT collect scratch.
        let fw_range = DriverBufferManager::get_buffer_type(SHF_EXECINSTR);
        assert!(fw_range != BoType::WRITE_COMBINE_DMA && fw_range != BoType::WRITE_COMBINE_SHAVE);
    }

    // elf_parser.cpp:363-379
    #[test]
    fn arch_from_device_id() {
        assert_eq!(to_arch_kind(PCI_DEVICE_ID_MTL), ArchKind::Npu3720);
        assert_eq!(to_arch_kind(PCI_DEVICE_ID_ARL), ArchKind::Npu3720);
        assert_eq!(to_arch_kind(PCI_DEVICE_ID_LNL), ArchKind::Npu4000);
        assert_eq!(to_arch_kind(PCI_DEVICE_ID_PTL_P), ArchKind::Npu5010);
        assert_eq!(to_arch_kind(PCI_DEVICE_ID_WCL), ArchKind::Npu5020);
        assert_eq!(to_arch_kind(PCI_DEVICE_ID_NVL), ArchKind::Npu6010);
        assert_eq!(to_arch_kind(0xdead), ArchKind::Unknown);
    }

    // elf_parser.hpp:143-153
    #[test]
    fn to_version_unpacks_major_minor() {
        let v = to_version((3u64 << 16) | 11);
        assert_eq!((v.get_major(), v.get_minor(), v.get_patch()), (3, 11, 0));
    }

    // elf_parser.cpp:736-779 + :802-873 via a synthetic NetworkMetadata.
    #[test]
    fn argument_properties_and_metadata() {
        let mut dev_tensor = TensorRef::new_1d("input", 16, crate::workload::DTYPE_U8);
        dev_tensor.dimensions = [1, 3, 16, 16, 0, 0, 0, 0];
        dev_tensor.dimensions_size = 4;
        dev_tensor.strides = [1, 2, 24, 6, 1, 0, 0, 0, 0];
        dev_tensor.strides_size = 5;
        dev_tensor.order = 0;
        dev_tensor.flags = TENSOR_REF_FLAG_DYNAMIC_STRIDES_SUPPORT;

        let mut net_tensor = TensorRef::new_1d("input", 16, crate::workload::DTYPE_FP16);
        net_tensor.order = 0x1342; // NHWC

        let mut node = OvNode::default();
        node.friendly_name[..7].copy_from_slice(b"node_in");
        node.node_type = OVNodeType::U8 as u32;
        node.shape = [1, 3, 16, 16, 0, 0, 0, 0];
        node.shape_size = 4;
        node.tensor_names_count = 1;
        node.tensor_names[0][0..2].copy_from_slice(b"t0");
        node.input_name[..2].copy_from_slice(b"in");

        let mut metadata = NetworkMetadata::default();
        metadata.m_in_tensor_descriptors.push(dev_tensor);
        metadata.m_net_inputs.push(net_tensor);
        metadata.m_ov_parameters.push(node);
        metadata.m_out_tensor_descriptors.push(TensorRef::new_1d(
            "output",
            4,
            crate::workload::DTYPE_FP32,
        ));
        metadata
            .m_net_outputs
            .push(TensorRef::new_1d("output", 4, crate::workload::DTYPE_FP32));
        metadata.m_identification.blob_name[..7].copy_from_slice(b"the.net");

        let mut result_node = OvNode::default();
        result_node.friendly_name[..8].copy_from_slice(b"node_out");
        result_node.node_type = OVNodeType::F32 as u32;
        result_node.shape = [4, 0, 0, 0, 0, 0, 0, 0];
        result_node.shape_size = 1;
        metadata.m_ov_results.push(result_node);

        let mut props = Vec::new();
        assert!(get_argument_properties(&metadata, &mut props));
        assert_eq!(props.len(), 2);

        let p0 = &props[0];
        assert_eq!(p0.type_, ZeGraphArgumentType::Input);
        assert_eq!(p0.quant_reverse_scale, 1.0); // :744
        assert_eq!(cstr_to_string(&p0.name), "input");
        assert_eq!(p0.dims, [1, 3, 16, 16, 1, 1, 1, 1]); // :697-703 pads with 1
        assert_eq!(p0.dims_count, 4);
        assert_eq!(p0.device_precision, ZeGraphArgumentPrecision::Uint8);
        assert_eq!(p0.device_layout, ZeGraphArgumentLayout::NCHW); // stride fallback
        assert_eq!(p0.network_precision, ZeGraphArgumentPrecision::Fp16);
        assert_eq!(p0.network_layout, ZeGraphArgumentLayout::NHWC); // order 0x1342
        assert!(p0.supports_dynamic_strides); // :707-708
        assert_eq!(cstr_to_string(&p0.debug_friendly_name), "node_in");
        assert_eq!(p0.associated_tensor_names_count, 1);
        assert_eq!(cstr_to_string(&p0.associated_tensor_names[0]), "t0");

        let p1 = &props[1];
        assert_eq!(p1.type_, ZeGraphArgumentType::Output);
        assert_eq!(p1.quant_reverse_scale, 0.0); // :763
        assert_eq!(p1.dims, [4, 1, 1, 1, 1, 1, 1, 1]);

        let mut args = Vec::new();
        assert!(get_argument_metadata(&metadata, &mut args));
        assert_eq!(args.len(), 2);
        assert_eq!(args[0].type_, ZeGraphArgumentType::Input);
        assert_eq!(args[0].stype, ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA);
        assert_eq!(cstr_to_string(&args[0].friendly_name), "node_in");
        assert_eq!(args[0].data_type, ZeGraphMetadataType::U8);
        assert_eq!(args[0].shape, [1, 3, 16, 16, 0, 0, 0, 0]);
        assert_eq!(args[0].shape_size, 4);
        assert_eq!(args[0].tensor_names_count, 1);
        assert_eq!(cstr_to_string(&args[0].input_name), "in");
        assert_eq!(args[1].type_, ZeGraphArgumentType::Output);
        assert_eq!(cstr_to_string(&args[1].friendly_name), "node_out");
        assert_eq!(args[1].data_type, ZeGraphMetadataType::F32);
    }

    // elf_parser.cpp:821-835 — the extension-limit failures.
    #[test]
    fn argument_metadata_limit_checks() {
        let mut node = OvNode::default();
        node.shape_size = (ZE_MAX_GRAPH_TENSOR_REF_DIMS + 1) as u32;
        let mut metadata = NetworkMetadata::default();
        metadata
            .m_net_inputs
            .push(TensorRef::new_1d("i", 1, crate::workload::DTYPE_U8));
        metadata.m_ov_parameters.push(node.clone());
        let mut args = Vec::new();
        assert!(!get_argument_metadata(&metadata, &mut args));

        let mut node = OvNode::default();
        node.tensor_names_count = (ZE_MAX_GRAPH_TENSOR_NAMES_SIZE + 1) as u32;
        let mut metadata = NetworkMetadata::default();
        metadata
            .m_net_inputs
            .push(TensorRef::new_1d("i", 1, crate::workload::DTYPE_U8));
        metadata.m_ov_parameters.push(node);
        let mut args = Vec::new();
        assert!(!get_argument_metadata(&metadata, &mut args));

        // Missing OV node -> default-initialized metadata entry (:847-850).
        let mut metadata = NetworkMetadata::default();
        metadata
            .m_net_inputs
            .push(TensorRef::new_1d("i", 1, crate::workload::DTYPE_U8));
        let mut args = Vec::new();
        assert!(get_argument_metadata(&metadata, &mut args));
        assert_eq!(args.len(), 1);
        assert_eq!(args[0].stype, 0);
    }

    // elf_parser.cpp:120-123 — the alignment/offset bookkeeping arithmetic.
    #[test]
    fn scratch_slice_arithmetic() {
        // ALIGN with a zero alignment must degrade to 1 (:120).
        assert_eq!(align_up(4096, 0 + 1), 4096);
        // Typical ALIGN behavior for the shared scratch offsets.
        assert_eq!(align_up(0, 64), 0);
        assert_eq!(align_up(1, 64), 64);
        assert_eq!(align_up(4097, 4096), 8192);
    }
}

#[cfg(test)]
mod wire_value_tests {
    use super::*;

    /// ze_graph_ext.h:127-162 / :166-188 wire-value pins (the Stage-7b
    /// l0diff differential exposed that the internal sequential
    /// discriminants are NOT the C ABI values).
    #[test]
    fn precision_and_layout_wire_values() {
        assert_eq!(ZeGraphArgumentPrecision::Fp32.to_wire(), 0x01);
        assert_eq!(ZeGraphArgumentPrecision::Fp16.to_wire(), 0x02);
        assert_eq!(ZeGraphArgumentPrecision::Uint16.to_wire(), 0x03);
        assert_eq!(ZeGraphArgumentPrecision::Uint8.to_wire(), 0x04);
        assert_eq!(ZeGraphArgumentPrecision::Bf16.to_wire(), 0x09);
        assert_eq!(ZeGraphArgumentPrecision::Uint32.to_wire(), 0x0A);
        assert_eq!(ZeGraphArgumentPrecision::Fp64.to_wire(), 0x0F);
        assert_eq!(ZeGraphArgumentPrecision::Uint64.to_wire(), 0x10);
        assert_eq!(ZeGraphArgumentPrecision::Nf4.to_wire(), 0x12);
        assert_eq!(ZeGraphArgumentPrecision::Fp4E2M1.to_wire(), 0x18);
        assert_eq!(ZeGraphArgumentLayout::Any.to_wire(), 0x00);
        assert_eq!(ZeGraphArgumentLayout::NCHW.to_wire(), 0x01);
        assert_eq!(ZeGraphArgumentLayout::NHWC.to_wire(), 0x02);
        assert_eq!(ZeGraphArgumentLayout::NCDHW.to_wire(), 0x03);
        assert_eq!(ZeGraphArgumentLayout::NDHWC.to_wire(), 0x04);
        assert_eq!(ZeGraphArgumentLayout::C.to_wire(), 0x60);
        assert_eq!(ZeGraphArgumentLayout::CHW.to_wire(), 0x80);
        assert_eq!(ZeGraphArgumentLayout::NC.to_wire(), 0xC1);
        assert_eq!(ZeGraphArgumentLayout::CN.to_wire(), 0xC2);
    }
}
