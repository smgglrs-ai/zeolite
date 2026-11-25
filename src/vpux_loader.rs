//! 1:1 Rust translation of the npu_compiler_elf VPUXLoader ELF loader core
//! (loader/src/vpux_loader.cpp) plus the pieces of the stack it leans on:
//! Reader (core/include/vpux_elf/reader.hpp), the DDR accessor
//! (core/include/vpux_elf/accessor.hpp), ManagedBuffer / DeviceBufferContainer
//! (loader/src/managed_buffer.cpp, device_buffer_container.cpp) and the DMA
//! relocations (loader/src/relocations.cpp).
//!
//! Every function and non-obvious branch carries a `// vpux_loader.cpp:NNN`
//! (or `reader.hpp:NNN` etc.) citation back to the C++ source. Control flow
//! and the order of operations are kept identical; C++ exceptions
//! (VPUX_ELF_THROW*) become Result<T, LoaderError>.
//!
//! Reused from crate::elf: Shdr64/Sym64/Rela64/Ehdr64 and the VPU section
//! constants. C++ VPUX_ELF_LOG calls are dropped (no logging in zeolite).

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::mem::size_of;
use std::sync::Arc;

use crate::elf::{
    Ehdr64, Rela64, Shdr64, Sym64, VPU_SHF_JIT, VPU_SHF_PROFOUTPUT, VPU_SHF_USERINPUT,
    VPU_SHF_USEROUTPUT, VPU_STT_ENTRY,
};

// --- constants: vpux_loader.cpp:30-41 ----------------------------------------

const LO_21_BIT_MASK: u32 = 0x001F_FFFF; // vpux_loader.cpp:30
const B21_B26_MASK: u32 = 0x07E0_0000; // vpux_loader.cpp:31
const ADDRESS_MASK: u32 = !0x00C0_0000u32; // vpux_loader.cpp:40
const SLICE_LENGTH: u64 = 2 * 1024 * 1024; // vpux_loader.cpp:41

// --- section-header constants not present in elf.rs (section_header.hpp) ----

const SHT_HASH: u32 = 5; // section_header.hpp:25
const SHT_DYNAMIC: u32 = 6; // section_header.hpp:26
const SHT_NOBITS: u32 = 8; // section_header.hpp:28
const SHT_REL: u32 = 9; // section_header.hpp:29
const SHT_SHLIB: u32 = 10; // section_header.hpp:30
const SHT_DYNSYM: u32 = 11; // section_header.hpp:31
const SHT_LOUSER: u32 = 0x8000_0000; // section_header.hpp:34
const SHT_HIUSER: u32 = 0xFFFF_FFFF; // section_header.hpp:35
const SHN_UNDEF: u32 = 0; // section_header.hpp:52

/// VPU_RT_SYMTAB = SHN_LOOS (vpu_extensions.hpp:236).
const VPU_RT_SYMTAB: u32 = 0xff20;

/// SHARABLE_BUFFER_ENABLED = 1 << 32 (buffer_specs.hpp:13).
pub const SHARABLE_BUFFER_ENABLED: u64 = 1u64 << 32;

// --- relocation types (vpu_extensions.hpp:23-197), only R_VPU_64 is in elf.rs

const R_VPU_64_OR: u32 = 1; // vpu_extensions.hpp:27
const R_VPU_DISP40_RTM: u32 = 2; // vpu_extensions.hpp:37
const R_VPU_64_LSHIFT: u32 = 3; // vpu_extensions.hpp:41
const R_VPU_32: u32 = 4; // vpu_extensions.hpp:44
const R_VPU_32_RTM: u32 = 5; // vpu_extensions.hpp:51
const R_VPU_32_SUM: u32 = 6; // vpu_extensions.hpp:55
const R_VPU_32_MULTICAST_BASE: u32 = 7; // vpu_extensions.hpp:59
const R_VPU_32_MULTICAST_BASE_SUB: u32 = 8; // vpu_extensions.hpp:63
const R_VPU_DISP28_MULTICAST_OFFSET: u32 = 9; // vpu_extensions.hpp:74
const R_VPU_DISP4_MULTICAST_OFFSET_CMP: u32 = 10; // vpu_extensions.hpp:85
const R_VPU_16_SUM: u32 = 1011; // vpu_extensions.hpp:89
const R_VPU_64_MULT: u32 = 1012; // vpu_extensions.hpp:93
const R_VPU_64_MULT_SUB: u32 = 1013; // vpu_extensions.hpp:97
const R_VPU_LO_21: u32 = 11; // vpu_extensions.hpp:106
const R_VPU_LO_21_SUM: u32 = 12; // vpu_extensions.hpp:111
const R_VPU_LO_21_MULTICAST_BASE: u32 = 13; // vpu_extensions.hpp:116
const R_VPU_16_LSB_21_RSHIFT_5: u32 = 14; // vpu_extensions.hpp:121
const R_VPU_LO_21_RSHIFT_4: u32 = 15; // vpu_extensions.hpp:126
const R_VPU_CMX_LOCAL_RSHIFT_5: u32 = 16; // vpu_extensions.hpp:131
const R_VPU_32_BIT_OR_B21_B26_UNSET: u32 = 17; // vpu_extensions.hpp:136
const R_VPU_64_BIT_OR_B21_B26_UNSET: u32 = 18; // vpu_extensions.hpp:141
const R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_16: u32 = 19; // vpu_extensions.hpp:146
const R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_CUSTOM: u32 = 20; // vpu_extensions.hpp:152
const R_VPU_32_BIT_OR_B21_B26_UNSET_HIGH_16: u32 = 21; // vpu_extensions.hpp:157
const R_VPU_32_BIT_OR_B21_B26_UNSET_LOW_16: u32 = 22; // vpu_extensions.hpp:162
const R_VPU_HIGH_27_BIT_OR: u32 = 23; // vpu_extensions.hpp:169
const R_VPU_32_OR_LO_19_LSB_21_RSHIFT_2: u32 = 24; // vpu_extensions.hpp:175
const R_VPU_DMA_TASK_INPUT: u32 = 25; // vpu_extensions.hpp:184
const R_VPU_DMA_TASK_OUTPUT: u32 = 26; // vpu_extensions.hpp:193
const R_VPU_DMA_TASK_INPUT_BIT: u32 = 27; // vpu_extensions.hpp:195
const R_PU_DMA_TASK_OUTPUT_BIT: u32 = 28; // vpu_extensions.hpp:197

/// elf64RSym: upper 32 bits of r_info.
fn elf64_r_sym(r_info: u64) -> u32 {
    (r_info >> 32) as u32
}

/// elf64RType: lower 32 bits of r_info.
fn elf64_r_type(r_info: u64) -> u32 {
    (r_info & 0xFFFF_FFFF) as u32
}

/// elf64STType.
fn elf64_st_type(st_info: u8) -> u8 {
    st_info & 0xf
}

// --- utils (core/src/utils/utils.cpp) -----------------------------------------

/// utils::normalizeAlignment (utils.cpp:41-43).
fn normalize_alignment(alignment: u64) -> u64 {
    if alignment == 0 { 1 } else { alignment }
}

/// utils::isPowerOfTwo (utils.cpp:45-47).
fn is_power_of_two(value: u64) -> bool {
    value != 0 && (value & (value - 1)) == 0
}

/// utils::hasNPUAccess (utils.cpp:49-51).
fn has_npu_access(section_flags: u64) -> bool {
    section_flags
        & (crate::elf::SHF_EXECINSTR | crate::elf::VPU_SHF_PROC_DPU | crate::elf::VPU_SHF_PROC_DMA
            | crate::elf::VPU_SHF_PROC_SHAVE)
        != 0
}

/// utils::isNetworkIO (utils.cpp:53-55).
fn is_network_io(section_flags: u64) -> bool {
    section_flags & (VPU_SHF_USERINPUT | VPU_SHF_USEROUTPUT | VPU_SHF_PROFOUTPUT) != 0
}

/// utils::hasMemoryFootprint (utils.cpp:57-66).
fn has_memory_footprint(section_type: u32) -> bool {
    !matches!(section_type, SHT_NOBITS | crate::elf::VPU_SHT_CMX_METADATA | crate::elf::VPU_SHT_CMX_WORKSPACE)
}

// --- errors (core/include/vpux_elf/utils/error.hpp) ---------------------------

/// The C++ TypedException kinds used by the loader (error.hpp:71-...).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    Access,     // ELF_ERROR_ACCESS
    Header,     // ELF_ERROR_HEADER
    Section,    // ELF_ERROR_SECTION
    Reloc,      // ELF_ERROR_RELOCATION
    Alloc,      // ELF_ERROR_ALLOCATION
    Range,      // ELF_ERROR_RANGE
    Sequence,   // ELF_ERROR_SEQUENCE
    Args,       // ELF_ERROR_ARGUMENTS
    ImplausibleState, // ELF_ERROR_IMPLAUSIBLE_STATE
    Runtime,    // ELF_ERROR_UNKNOWN / std::runtime_error
}

#[derive(Debug, Clone)]
pub struct LoaderError {
    pub kind: ErrorKind,
    pub message: String,
}

impl std::fmt::Display for LoaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for LoaderError {}

fn err(kind: ErrorKind, message: impl Into<String>) -> LoaderError {
    LoaderError {
        kind,
        message: message.into(),
    }
}

// --- DeviceBuffer (loader/include/vpux_headers/device_buffer.hpp) -------------

pub const DEVICE_BUFFER_MAX_STRIDES: usize = 5; // device_buffer.hpp:23
pub type DeviceBufferStrides = [u32; DEVICE_BUFFER_MAX_STRIDES];

/// device_buffer.hpp:25-89. Non-owning (cpu_addr, vpu_addr, size) pair plus
/// optional user strides. Rust layout note: the Option<[u32; 5]> is a Rust
/// representation of std::optional<std::array>; the C++ class has no
/// static_asserts on its layout.
#[derive(Clone, Copy)]
pub struct DeviceBuffer {
    cpu_addr: *mut u8,
    vpu_addr: u64,
    size: usize,
    user_strides: Option<DeviceBufferStrides>,
}

// The cpu_addr raw pointer is a plain address value (the C++ class is copied
// around freely across threads); safe to share.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl Default for DeviceBuffer {
    /// DeviceBuffer() (device_buffer.hpp:28).
    fn default() -> Self {
        DeviceBuffer {
            cpu_addr: std::ptr::null_mut(),
            vpu_addr: 0,
            size: 0,
            user_strides: None,
        }
    }
}

impl DeviceBuffer {
    /// DeviceBuffer(cpu_addr, vpu_addr, size) (device_buffer.hpp:30-31).
    pub fn new(cpu_addr: *mut u8, vpu_addr: u64, size: usize) -> DeviceBuffer {
        DeviceBuffer {
            cpu_addr,
            vpu_addr,
            size,
            user_strides: None,
        }
    }

    pub fn cpu_addr(&self) -> *mut u8 {
        self.cpu_addr
    }

    pub fn vpu_addr(&self) -> u64 {
        self.vpu_addr
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// set_user_strides (device_buffer.hpp:77-79).
    pub fn set_user_strides(&mut self, strides: DeviceBufferStrides) {
        self.user_strides = Some(strides);
    }

    /// get_user_stride (device_buffer.hpp:80-82).
    pub fn get_user_stride(&self) -> Option<DeviceBufferStrides> {
        self.user_strides
    }
}

// --- BufferSpecs (loader/include/vpux_headers/buffer_specs.hpp) ----------------

/// buffer_specs.hpp:15-28.
#[derive(Clone, Copy, Debug, Default)]
pub struct BufferSpecs {
    pub alignment: u64,
    pub size: u64,
    pub proc_flags: u64, // Elf_Xword
}

impl BufferSpecs {
    pub fn new(alignment: u64, size: u64, proc_flags: u64) -> BufferSpecs {
        BufferSpecs {
            alignment,
            size,
            proc_flags,
        }
    }

    /// isSharable (buffer_specs.hpp:25-27).
    pub fn is_sharable(&self) -> bool {
        self.proc_flags & SHARABLE_BUFFER_ENABLED != 0
    }
}

// --- BufferDetails (loader/include/vpux_headers/buffer_details.hpp) ------------

/// buffer_details.hpp:8-14.
#[derive(Clone, Copy, Debug, Default)]
pub struct BufferDetails {
    pub has_data: bool,
    pub is_shared: bool,
    pub is_processed: bool,
}

// --- BufferManager (loader/include/vpux_headers/buffer_manager.hpp) -----------

/// buffer_manager.hpp:15-41. The elf::BufferManager callback interface; the
/// driver-side implementation (elf_parser.cpp DriverBufferManager) owns the
/// actual device allocations. Send + Sync so a VpuxLoader can be held inside
/// shared (Arc) HostParsedInference objects, as the C++ shared_ptrs are.
pub trait BufferManager: Send + Sync {
    /// allocate (buffer_manager.hpp:17).
    fn allocate(&self, specs: &BufferSpecs) -> Result<DeviceBuffer, LoaderError>;
    /// deallocate (buffer_manager.hpp:18).
    fn deallocate(&self, dev_address: &mut DeviceBuffer);
    /// lock (buffer_manager.hpp:34): pin the buffer in DDR / obtain cpu_addr.
    fn lock(&self, dev_address: &DeviceBuffer);
    /// unlock (buffer_manager.hpp:37).
    fn unlock(&self, dev_address: &DeviceBuffer);
    /// copy (buffer_manager.hpp:38). C++ passes (to, from, count); the Rust
    /// port derives count from the slice.
    fn copy(&self, to: &mut DeviceBuffer, from: &[u8]) -> Result<usize, LoaderError>;
}

// --- ManagedBuffer (loader/src/managed_buffer.cpp) -----------------------------

/// The three ManagedBuffer subclasses (managed_buffer.hpp:17-81) as one enum.
/// `Static` points into the ELF blob, `Dynamic` owns host memory, `Allocated`
/// is owned by the BufferManager (deallocate via `deallocate()`; Rust has no
/// destructor back-reference to the manager, so the VpuxLoader's Drop does it).
pub struct ManagedBuffer {
    dev_buffer: DeviceBuffer,
    specs: BufferSpecs,
    kind: ManagedBufferKind,
}

enum ManagedBufferKind {
    Static,
    Dynamic(Vec<u8>),
    Allocated,
}

impl ManagedBuffer {
    /// ManagedBuffer(bSpecs) base (managed_buffer.cpp:35-36).
    fn base(specs: BufferSpecs, kind: ManagedBufferKind) -> ManagedBuffer {
        ManagedBuffer {
            dev_buffer: DeviceBuffer::default(),
            specs,
            kind,
        }
    }

    /// StaticBuffer(cpuAddr, bSpecs) (managed_buffer.cpp:117-119):
    /// vpu_addr is the cpu pointer value reinterpreted as uintptr_t.
    pub fn static_new(cpu_addr: *mut u8, specs: BufferSpecs) -> ManagedBuffer {
        let mut b = ManagedBuffer::base(specs, ManagedBufferKind::Static);
        b.dev_buffer = DeviceBuffer::new(cpu_addr, cpu_addr as u64, b.specs.size as usize);
        b
    }

    /// DynamicBuffer(bSpecs) (managed_buffer.cpp:82-107).
    pub fn dynamic_new(specs: BufferSpecs) -> Result<ManagedBuffer, LoaderError> {
        // Reject unreasonable attacker-controlled alignment up front.
        const MAX_ALIGNMENT: usize = 1 << 16;
        let requested_alignment = normalize_alignment(specs.alignment);

        if !is_power_of_two(requested_alignment) {
            return Err(err(ErrorKind::Runtime, "Requested alignment is not a power of 2"));
        }
        if requested_alignment > MAX_ALIGNMENT as u64 {
            return Err(err(ErrorKind::Args, "Unreasonable alignment"));
        }

        const DEFAULT_SAFE_ALIGNMENT: usize = 64;
        let buffer_alignment = if (requested_alignment as usize) < DEFAULT_SAFE_ALIGNMENT {
            DEFAULT_SAFE_ALIGNMENT
        } else {
            requested_alignment as usize
        };

        // alignUp (utils.cpp:30-35).
        let align_up = |size: usize, alignment: usize| -> usize {
            if size != 0 && alignment != 0 {
                ((size + alignment - 1) / alignment) * alignment
            } else {
                size
            }
        };
        let buffer_size = align_up(specs.size as usize, DEFAULT_SAFE_ALIGNMENT);
        let total = buffer_size + buffer_alignment; // checked above vs usize::MAX by the size bounds
        if specs.size > usize::MAX as u64 || total < buffer_size {
            return Err(err(ErrorKind::Args, "size+align overflow"));
        }

        let data = vec![0u8; total];
        let buffer_base = data.as_ptr() as usize;
        let buffer_base_aligned = align_up(buffer_base, buffer_alignment);
        if buffer_base_aligned < buffer_base {
            return Err(err(ErrorKind::Runtime, "Invalid aligned base"));
        }
        let pad = buffer_base_aligned - buffer_base;
        if (specs.size as usize) > data.len() || pad > data.len() - (specs.size as usize) {
            return Err(err(ErrorKind::Alloc, "Usable buffer range exceeds parent buffer"));
        }

        let mut b = ManagedBuffer::base(specs, ManagedBufferKind::Dynamic(data));
        b.dev_buffer = DeviceBuffer::new(
            buffer_base_aligned as *mut u8,
            buffer_base_aligned as u64,
            b.specs.size as usize,
        );
        Ok(b)
    }

    /// AllocatedDeviceBuffer(bManager, bSpecs) (managed_buffer.cpp:61-71).
    pub fn allocated_new(
        bm: &dyn BufferManager,
        specs: BufferSpecs,
    ) -> Result<ManagedBuffer, LoaderError> {
        let mut b = ManagedBuffer::base(specs, ManagedBufferKind::Allocated);
        b.dev_buffer = bm.allocate(&b.specs)?;
        if b.dev_buffer.vpu_addr() != 0 && (b.dev_buffer.size() as u64) < b.specs.size {
            return Err(err(ErrorKind::Alloc, "Failed to allocate DeviceBuffer"));
        }
        Ok(b)
    }

    /// getBuffer (managed_buffer.cpp:38-40).
    pub fn get_buffer(&self) -> DeviceBuffer {
        self.dev_buffer
    }

    /// resetBuffer (managed_buffer.cpp:42-44).
    pub fn reset_buffer(&mut self, new_buffer: DeviceBuffer) {
        self.dev_buffer = new_buffer;
    }

    /// getBufferSpecs (managed_buffer.cpp:46-48).
    pub fn get_buffer_specs(&self) -> BufferSpecs {
        self.specs
    }

    /// lock (managed_buffer.cpp:50-52 base no-op; AllocatedDeviceBuffer override
    /// managed_buffer.cpp:78-80 forwards to the manager).
    pub fn lock(&self, bm: &dyn BufferManager) {
        if let ManagedBufferKind::Allocated = self.kind {
            bm.lock(&self.dev_buffer);
        }
    }

    /// unlock (managed_buffer.cpp:54-56 / 82-84).
    pub fn unlock(&self, bm: &dyn BufferManager) {
        if let ManagedBufferKind::Allocated = self.kind {
            bm.unlock(&self.dev_buffer);
        }
    }

    /// load (managed_buffer.cpp:58-64 base; AllocatedDeviceBuffer override
    /// managed_buffer.cpp:86-88 goes through the manager copy).
    pub fn load(
        &mut self,
        bm: &dyn BufferManager,
        from: *const u8,
        count: usize,
    ) -> Result<(), LoaderError> {
        if let ManagedBufferKind::Allocated = self.kind {
            let src = unsafe { std::slice::from_raw_parts(from, count) };
            bm.copy(&mut self.dev_buffer, src)?;
            return Ok(());
        }
        if from.is_null() {
            return Err(err(ErrorKind::Args, "nullptr source buffer"));
        }
        if self.dev_buffer.cpu_addr().is_null() {
            return Err(err(ErrorKind::Runtime, "DeviceBuffer not initialized"));
        }
        if count > self.dev_buffer.size() {
            return Err(err(ErrorKind::Args, "copy size exceeds buffer size"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(from, self.dev_buffer.cpu_addr(), count);
        }
        Ok(())
    }

    /// loadWithLock (managed_buffer.cpp:70-73).
    pub fn load_with_lock(
        &mut self,
        bm: &dyn BufferManager,
        from: *const u8,
        count: usize,
    ) -> Result<(), LoaderError> {
        self.lock(bm);
        let res = self.load(bm, from, count);
        self.unlock(bm);
        res
    }

    /// createNew: AllocatedDeviceBuffer::createNew (managed_buffer.cpp:74-76),
    /// DynamicBuffer::createNew (managed_buffer.cpp:109-111) and
    /// StaticBuffer::createNew (managed_buffer.cpp:121-123 — returns a
    /// DynamicBuffer!).
    pub fn create_new(&self, bm: &dyn BufferManager) -> Result<ManagedBuffer, LoaderError> {
        match self.kind {
            ManagedBufferKind::Allocated => ManagedBuffer::allocated_new(bm, self.specs),
            ManagedBufferKind::Dynamic(_) | ManagedBufferKind::Static => {
                ManagedBuffer::dynamic_new(self.specs)
            }
        }
    }

    /// AllocatedDeviceBuffer::~AllocatedDeviceBuffer (managed_buffer.cpp:63-66).
    pub fn deallocate(&mut self, bm: &dyn BufferManager) {
        if let ManagedBufferKind::Allocated = self.kind {
            bm.deallocate(&mut self.dev_buffer);
        }
    }
}

// --- AccessManager (core/include/vpux_elf/accessor.hpp) -------------------------

/// AccessManager (accessor.hpp:27-43). `read` covers both readInternal's data
/// fetch and readExternal; the loader only ever reads. Send + Sync: the
/// driver's DriverAccessManager is shared between the ElfParser and every
/// loader's Reader (a raw pointer in C++, an Arc/Box here).
pub trait AccessManager: Send + Sync {
    fn size(&self) -> usize;
    /// Bulk read (used by the Reader for headers/tables and by typed
    /// section-data access).
    fn read(&self, offset: usize, buf: &mut [u8]) -> Result<(), LoaderError>;
    /// readInternal (accessor.hpp:37): create a ManagedBuffer holding the
    /// section data at `offset`.
    fn read_internal(
        &self,
        bm: &dyn BufferManager,
        offset: usize,
        specs: &BufferSpecs,
    ) -> Result<ManagedBuffer, LoaderError>;
}

/// DDRAccessManager<DDRStandardEmplace, HybridBufferFactory>
/// (accessor.hpp:133-183 + 115-131): owns the blob, emplaces a StaticBuffer
/// when the in-blob address satisfies the alignment, otherwise builds an
/// Allocated (NPU-access) or Dynamic (host) buffer and copies the data in.
pub struct DdrAccessManager {
    blob: Box<[u8]>, // boxed so emplaced pointers stay valid
}

impl DdrAccessManager {
    pub fn new(blob: Vec<u8>) -> DdrAccessManager {
        DdrAccessManager {
            blob: blob.into_boxed_slice(),
        }
    }

    /// DDRStandardEmplace::canEmplace (accessor.hpp:51-65).
    fn can_emplace(addr: usize, specs: &BufferSpecs) -> bool {
        if specs.alignment != 0 {
            if !is_power_of_two(specs.alignment) {
                return false;
            }
            if (addr & (specs.alignment as usize - 1)) != 0 {
                return false;
            }
        }
        true
    }
}

impl AccessManager for DdrAccessManager {
    fn size(&self) -> usize {
        self.blob.len()
    }

    fn read(&self, offset: usize, buf: &mut [u8]) -> Result<(), LoaderError> {
        // DDRAccessManagerBase::readExternal bounds check (accessor.hpp:140-141).
        if offset > self.blob.len() || buf.len() > self.blob.len() - offset {
            return Err(err(ErrorKind::Access, "Read request out of bounds"));
        }
        buf.copy_from_slice(&self.blob[offset..offset + buf.len()]);
        Ok(())
    }

    fn read_internal(
        &self,
        bm: &dyn BufferManager,
        offset: usize,
        specs: &BufferSpecs,
    ) -> Result<ManagedBuffer, LoaderError> {
        // accessor.hpp:167.
        if offset > self.blob.len() || (specs.size as usize) > self.blob.len() - offset {
            return Err(err(ErrorKind::Access, "Read request out of bounds"));
        }

        let target_addr = unsafe { self.blob.as_ptr().add(offset) as *mut u8 };

        if Self::can_emplace(target_addr as usize, specs) {
            // BufferFactoryBase::getEmplacedBuffer (accessor.hpp:85-91).
            return Ok(ManagedBuffer::static_new(target_addr, *specs));
        }

        // HybridBufferFactory::getAllocatedBuffer (accessor.hpp:120-127).
        let buffer = if has_npu_access(specs.proc_flags) {
            ManagedBuffer::allocated_new(bm, *specs)?
        } else {
            ManagedBuffer::dynamic_new(*specs)?
        };
        // accessor.hpp:175-176: lock + memcpy of the buffer's full size.
        buffer.lock(bm);
        unsafe {
            std::ptr::copy_nonoverlapping(
                target_addr as *const u8,
                buffer.get_buffer().cpu_addr(),
                buffer.get_buffer().size(),
            );
        }
        buffer.unlock(bm);
        Ok(buffer)
    }
}

// --- DmaSymbolEntry (core/include/vpux_elf/types/dma_symbol_entry.hpp) ---------

pub const DMA_SYMBOL_MAX_TENSOR_DIMENSIONS: usize = 6; // dma_symbol_entry.hpp:18

/// DmaSymbolEntry (dma_symbol_entry.hpp:20-31), packed layout, 144 bytes,
/// align 8 (static_asserts at dma_symbol_entry.hpp:33-34).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DmaSymbolEntry {
    pub io_index: u32,
    pub reserved: [u8; 4], // padding to align the next member to 8 bytes
    pub address: u64,
    pub shapes: [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    pub strides: [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    pub tile_offsets: [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    pub dma_shapes: [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    pub dma_strides: [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    pub dma_size: u32,
    pub reserved2: [u8; 4], // padding to make the struct size a multiple of 8
}

impl Default for DmaSymbolEntry {
    fn default() -> Self {
        DmaSymbolEntry {
            io_index: 0,
            reserved: [0; 4],
            address: 0,
            shapes: [0; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
            strides: [0; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
            tile_offsets: [0; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
            dma_shapes: [0; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
            dma_strides: [0; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
            dma_size: 0,
            reserved2: [0; 4],
        }
    }
}

// --- DmaDescriptor (3rdparty/nnrt/details/api/vpu_dma_hw_40xx.h:306-412) -------

/// The fields of the 192-byte DmaDescriptor the DMA relocations touch, laid
/// out at their exact C offsets (static_assert 192 at vpu_dma_hw_40xx.h:414).
/// Bitfield members (src_dyn_size_cfg etc.) are widened to plain u16 slots.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DmaDescriptor {
    pub link_addr: u64,      // +0   link_address union
    pub lba_addr: u32,       // +8
    pub src_aub: u8,         // +12
    pub rsvd2: u8,           // +13
    pub dst_aub: u8,         // +14
    pub rsvd3: u8,           // +15
    pub cfg: u64,            // +16
    pub width: DmaSrcDstU32, // +24  remote_width_fetch union
    pub acc_info: u64,       // +32  DmaAccInfo union (u64)
    pub src_offsetof: u64,   // +40
    pub dst_offsetof: u64,   // +48
    pub sba_addr: u32,       // +56
    pub dba_addr: u32,       // +60
    pub barrier: [u64; 4],   // +64  DmaBarrierCfg
    pub dim_size_1: DmaSrcDstU32, // +96
    pub stride_src_1: u32,   // +104
    pub stride_dst_1: u32,   // +108
    pub dim_size_2: DmaSrcDstU32, // +112
    pub stride_src_2: u32,   // +120
    pub stride_dst_2: u32,   // +124
    pub dim_size_src_3: u16, // +128
    pub dim_size_src_4: u16, // +130
    pub dim_size_dst_3: u16, // +132
    pub dim_size_dst_4: u16, // +134
    pub dim_size_src_5: u16, // +136
    pub src_dyn_size_cfg: u16, // +138 (2-bit field + 14 rsvd)
    pub dim_size_dst_5: u16, // +140
    pub dst_dyn_size_cfg: u16, // +142
    pub stride_src_3: u32,   // +144
    pub stride_dst_3: u32,   // +148
    pub stride_src_4: u32,   // +152
    pub stride_dst_4: u32,   // +156
    pub stride_src_5: u32,   // +160
    pub stride_dst_5: u32,   // +164
    pub task_dyn_id: u16,    // +168
    pub rsvd8: u16,          // +170
    pub task_dyn_addr: u32,  // +172
    pub ptr_wr_addr: u32,    // +176
    pub rsvd9: u32,          // +180
    pub pad: u64,            // +184 padding to 32-byte alignment
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DmaSrcDstU32 {
    pub src: u32,
    pub dst: u32,
}

impl Default for DmaDescriptor {
    fn default() -> Self {
        DmaDescriptor {
            link_addr: 0,
            lba_addr: 0,
            src_aub: 0,
            rsvd2: 0,
            dst_aub: 0,
            rsvd3: 0,
            cfg: 0,
            width: DmaSrcDstU32::default(),
            acc_info: 0,
            src_offsetof: 0,
            dst_offsetof: 0,
            sba_addr: 0,
            dba_addr: 0,
            barrier: [0; 4],
            dim_size_1: DmaSrcDstU32::default(),
            stride_src_1: 0,
            stride_dst_1: 0,
            dim_size_2: DmaSrcDstU32::default(),
            stride_src_2: 0,
            stride_dst_2: 0,
            dim_size_src_3: 0,
            dim_size_src_4: 0,
            dim_size_dst_3: 0,
            dim_size_dst_4: 0,
            dim_size_src_5: 0,
            src_dyn_size_cfg: 0,
            dim_size_dst_5: 0,
            dst_dyn_size_cfg: 0,
            stride_src_3: 0,
            stride_dst_3: 0,
            stride_src_4: 0,
            stride_dst_4: 0,
            stride_src_5: 0,
            stride_dst_5: 0,
            task_dyn_id: 0,
            rsvd8: 0,
            task_dyn_addr: 0,
            ptr_wr_addr: 0,
            rsvd9: 0,
            pad: 0,
        }
    }
}

// --- unaligned load/store helpers (the C++ code reinterpret_casts and the
//     targets are not guaranteed naturally aligned from Rust's viewpoint) -------

unsafe fn rd16(p: *mut u8) -> u16 {
    (p as *const u16).read_unaligned()
}
unsafe fn wr16(p: *mut u8, v: u16) {
    (p as *mut u16).write_unaligned(v)
}
unsafe fn rd32(p: *mut u8) -> u32 {
    (p as *const u32).read_unaligned()
}
unsafe fn wr32(p: *mut u8, v: u32) {
    (p as *mut u32).write_unaligned(v)
}
unsafe fn rd64(p: *mut u8) -> u64 {
    (p as *const u64).read_unaligned()
}
unsafe fn wr64(p: *mut u8, v: u64) {
    (p as *mut u64).write_unaligned(v)
}

// --- to_dpu_multicast (vpux_loader.cpp:43-70) ----------------------------------

fn to_dpu_multicast(
    addr: u32,
    offset1: &mut u32,
    offset2: &mut u32,
    offset3: &mut u32,
) -> Result<u32, LoaderError> {
    // vpux_loader.cpp:44-45
    let bare_ptr = addr & ADDRESS_MASK;
    let broadcast_mask = (addr & !ADDRESS_MASK) >> 20;

    // vpux_loader.cpp:47-50
    const MULTICAST_MASKS: [u16; 16] = [
        0x0000, 0x0001, 0x0002, 0x0003, 0x0012, 0x0011, 0x0010, 0x0030, 0x0211, 0x0210, 0x0310,
        0x0320, 0x3210, 0x3210, 0x3210, 0x3210,
    ];

    // vpux_loader.cpp:52
    if broadcast_mask >= 16 {
        return Err(err(ErrorKind::Range, "Broadcast mask out of range"));
    }
    let multicast_mask = MULTICAST_MASKS[broadcast_mask as usize];

    // vpux_loader.cpp:55 (0xffff is not in the table, so this never fires
    // today — translated anyway).
    if multicast_mask == 0xffff {
        return Err(err(ErrorKind::Range, "Got an invalid multicast mask"));
    }

    // vpux_loader.cpp:57-60
    let base_mask = ((multicast_mask as u32) & 0xf) << 20;
    *offset1 *= ((multicast_mask >> 4) & 0xf) as u32;
    *offset2 *= ((multicast_mask >> 8) & 0xf) as u32;
    *offset3 *= ((multicast_mask >> 12) & 0xf) as u32;

    Ok(bare_ptr | base_mask) // vpux_loader.cpp:62
}

fn to_dpu_multicast_base(addr: u32) -> Result<u32, LoaderError> {
    // vpux_loader.cpp:65-70
    let mut offset1 = 0u32;
    let mut offset2 = 0u32;
    let mut offset3 = 0u32;
    to_dpu_multicast(addr, &mut offset1, &mut offset2, &mut offset3)
}

// --- relocation lambdas (vpux_loader.cpp:72-423) --------------------------------
//
// Each C++ lambda `VPU_*_Relocation` becomes `vpu_*_relocation` with the same
// arithmetic (including C++ unsigned wrap-around semantics via wrapping ops).
// targetSym.st_value/st_size map to Sym64::st_value/st_size.

type RelocationFunc = fn(*mut u8, &Sym64, i64) -> Result<(), LoaderError>;

/// vpux_loader.cpp:72-80.
fn vpu_16_bit_sum_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let v = rd16(target_addr);
        wr16(target_addr, v.wrapping_add((sym_val.wrapping_add(addend as u64)) as u16));
    }
    Ok(())
}

/// vpux_loader.cpp:82-90.
fn vpu_64_bit_mult_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    _addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let v = rd64(target_addr);
        wr64(target_addr, v.wrapping_mul(sym_val));
    }
    Ok(())
}

/// vpux_loader.cpp:92-100.
fn vpu_64_bit_mult_sub_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let v = rd64(target_addr);
        wr64(
            target_addr,
            v.wrapping_mul((addend.wrapping_sub(sym_val as i64)) as u64),
        );
    }
    Ok(())
}

/// vpux_loader.cpp:102-109.
fn vpu_64_bit_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        wr64(target_addr, sym_val.wrapping_add(addend as u64));
    }
    Ok(())
}

/// vpux_loader.cpp:111-119.
fn vpu_64_bit_or_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let v = rd64(target_addr);
        wr64(target_addr, v | sym_val.wrapping_add(addend as u64));
    }
    Ok(())
}

/// vpux_loader.cpp:121-130.
fn vpu_64_bit_lshift_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    _addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let v = rd64(target_addr);
        wr64(target_addr, v.wrapping_shl(sym_val as u32));
    }
    Ok(())
}

/// vpux_loader.cpp:132-143.
fn vpu_disp40_rtm_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    let sym_size = target_sym.st_size;
    let mask: u64 = 0xffffffffff;
    unsafe {
        let masked_addr = rd64(target_addr) & mask;
        let v = rd64(target_addr);
        wr64(
            target_addr,
            v | (sym_val.wrapping_add(addend.wrapping_mul((masked_addr & (sym_size - 1)) as i64) as u64)) & mask,
        );
    }
    Ok(())
}

/// vpux_loader.cpp:145-152.
fn vpu_32_bit_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        wr32(
            target_addr,
            sym_val.wrapping_add(addend as u64) as u32,
        );
    }
    Ok(())
}

/// vpux_loader.cpp:154-163.
fn vpu_32_bit_rtm_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    let sym_size = target_sym.st_size;
    unsafe {
        let v = rd32(target_addr);
        wr32(
            target_addr,
            sym_val.wrapping_add(addend.wrapping_mul((v & (sym_size as u32 - 1)) as i64) as u64) as u32,
        );
    }
    Ok(())
}

/// vpux_loader.cpp:165-173.
fn vpu_32_bit_sum_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let v = rd32(target_addr);
        wr32(target_addr, v.wrapping_add(sym_val.wrapping_add(addend as u64) as u32));
    }
    Ok(())
}

/// vpux_loader.cpp:175-183.
fn vpu_32_multicast_base_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        wr32(
            target_addr,
            to_dpu_multicast_base(sym_val.wrapping_add(addend as u64) as u32)?,
        );
    }
    Ok(())
}

/// vpux_loader.cpp:185-193.
fn vpu_32_multicast_base_sub_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let v = rd32(target_addr);
        wr32(
            target_addr,
            to_dpu_multicast_base(sym_val.wrapping_add(addend as u64) as u32)?.wrapping_sub(v),
        );
    }
    Ok(())
}

/// vpux_loader.cpp:195-210.
fn vpu_disp28_multicast_offset_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        // 1024 * 1024 >> 4 as HW requirement (vpux_loader.cpp:202-203)
        let mut offs = [
            (SLICE_LENGTH >> 4) as u32,
            (SLICE_LENGTH >> 4) as u32,
            (SLICE_LENGTH >> 4) as u32,
        ];
        {
            // In-place multiply of the three offsets, exactly as the C++
            // passes &offs[0..2].
            let p = offs.as_mut_ptr();
            to_dpu_multicast(
                sym_val.wrapping_add(addend as u64) as u32,
                &mut *p,
                &mut *p.add(1),
                &mut *p.add(2),
            )?;
        }

        let index = rd32(target_addr) >> 4;
        if index >= (offs.len() as u32) {
            return Err(err(ErrorKind::Reloc, "Multicast offset index out of range"));
        }
        let v = rd32(target_addr);
        wr32(target_addr, (v & 0xf) | (offs[index as usize] << 4));
    }
    Ok(())
}

/// vpux_loader.cpp:212-227.
fn vpu_disp4_multicast_offset_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let mut offs = [
            (SLICE_LENGTH >> 4) as u32,
            (SLICE_LENGTH >> 4) as u32,
            (SLICE_LENGTH >> 4) as u32,
        ];
        {
            let p = offs.as_mut_ptr();
            to_dpu_multicast(
                sym_val.wrapping_add(addend as u64) as u32,
                &mut *p,
                &mut *p.add(1),
                &mut *p.add(2),
            )?;
        }

        let index = rd32(target_addr) & 0xf;
        if index >= (offs.len() as u32) {
            return Err(err(ErrorKind::Reloc, "Multicast offset index out of range"));
        }
        let v = rd32(target_addr);
        wr32(target_addr, (v & 0xfffffff0) | ((offs[index as usize] != 0) as u32));
    }
    Ok(())
}

/// vpux_loader.cpp:229-238.
fn vpu_lo_21_bit_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let patch_addr = sym_val.wrapping_add(addend as u64) as u32 & LO_21_BIT_MASK;
        let v = rd32(target_addr);
        wr32(target_addr, (v & !LO_21_BIT_MASK) | patch_addr);
    }
    Ok(())
}

/// vpux_loader.cpp:240-249.
fn vpu_lo_21_bit_sum_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let patch_addr = sym_val.wrapping_add(addend as u64) as u32 & LO_21_BIT_MASK;
        let v = rd32(target_addr);
        wr32(target_addr, v.wrapping_add(patch_addr));
    }
    Ok(())
}

/// vpux_loader.cpp:251-260.
fn vpu_lo_21_bit_multicast_base_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let patch_addr = sym_val.wrapping_add(addend as u64) as u32 & LO_21_BIT_MASK;
        wr32(target_addr, to_dpu_multicast_base(patch_addr)?);
    }
    Ok(())
}

/// vpux_loader.cpp:262-275.
fn vpu_16_bit_lsb_21_rshift_5_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let mask: u32 = 0x001F_FFFF; // only keep last 21 bits
        let lsb_16_mask: u32 = 0xFFFF;
        let v = rd32(target_addr);
        wr32(
            target_addr,
            (v & !lsb_16_mask) | ((sym_val.wrapping_add(addend as u64) as u32 & mask) >> 5),
        );
    }
    Ok(())
}

/// vpux_loader.cpp:277-287.
fn vpu_lo_21_bit_rshift_4_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let patch_addr = (sym_val.wrapping_add(addend as u64) as u32 & LO_21_BIT_MASK) >> 4;
        let v = rd32(target_addr);
        wr32(target_addr, (v & !LO_21_BIT_MASK) | patch_addr);
    }
    Ok(())
}

/// vpux_loader.cpp:289-299.
fn vpu_cmx_local_rshift_5_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let cmx_tile_select_mask: u32 = !B21_B26_MASK;
        let patch_addr = (sym_val.wrapping_add(addend as u64) as u32 & cmx_tile_select_mask) >> 5;
        wr32(target_addr, patch_addr);
    }
    Ok(())
}

/// vpux_loader.cpp:301-312.
fn vpu_32_bit_or_b21_b26_unset_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let b21_b26_unset_mask: u32 = !B21_B26_MASK;
        let patch_addr = sym_val.wrapping_add(addend as u64) as u32 & b21_b26_unset_mask;
        let v = rd32(target_addr);
        wr32(target_addr, v | patch_addr);
    }
    Ok(())
}

/// vpux_loader.cpp:314-325.
fn vpu_64_bit_or_b21_b26_unset_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let b21_b26_unset_mask: u64 = !B21_B26_MASK as u64;
        let patch_addr = sym_val.wrapping_add(addend as u64) & b21_b26_unset_mask;
        let v = rd64(target_addr);
        wr64(target_addr, v | patch_addr);
    }
    Ok(())
}

/// vpux_loader.cpp:327-340.
fn vpu_16_bit_lsb_21_rshift_5_lshift_16_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let mask: u32 = 0x001F_FFFF;
        let msb_16_mask: u32 = 0xFFFF0000;
        let v = rd32(target_addr);
        wr32(
            target_addr,
            (v & !msb_16_mask) | (((sym_val.wrapping_add(addend as u64) as u32 & mask) >> 5) << 16),
        );
    }
    Ok(())
}

/// vpux_loader.cpp:342-370 (preemption workaround, ticket #E-97614).
fn vpu_16_bit_lsb_21_rshift_5_lshift_custom_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let mask: u32 = 0x001F_FFFF;
        let preemtion_work_around_16_mask: u32 = 0xFFFE4000;

        let v = rd32(target_addr);
        wr32(target_addr, v & !preemtion_work_around_16_mask);

        let src_value = (sym_val.wrapping_add(addend as u64) as u32 & mask) >> 5;

        // set [17:31] bits
        let mut converted_value = (src_value & !1) << 16;
        // set [14] bit
        converted_value |= (src_value & 1) << 14;

        let v = rd32(target_addr);
        wr32(target_addr, v | converted_value);
    }
    Ok(())
}

/// vpux_loader.cpp:372-384.
fn vpu_32_bit_or_b21_b26_unset_high_16_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let b21_b26_unset_mask: u64 = !B21_B26_MASK as u64;
        // C++: patchAddr = (uint32_t)(S + A) & mask; *addr(u16) |= patchAddr >> 16
        let patch_addr =
            ((sym_val.wrapping_add(addend as u64) as u32) as u64) & b21_b26_unset_mask;
        let v = rd16(target_addr);
        wr16(target_addr, v | ((patch_addr >> 16) as u16));
    }
    Ok(())
}

/// vpux_loader.cpp:386-398.
fn vpu_32_bit_or_b21_b26_unset_low_16_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let b21_b26_unset_mask: u64 = !B21_B26_MASK as u64;
        // C++: patchAddr = (uint16_t)(S + A) & mask; *addr |= patchAddr & 0xFFFF
        let patch_addr =
            ((sym_val.wrapping_add(addend as u64) as u16) as u64) & b21_b26_unset_mask;
        let v = rd16(target_addr);
        wr16(target_addr, v | ((patch_addr & 0xFFFF) as u16));
    }
    Ok(())
}

/// vpux_loader.cpp:400-411.
fn vpu_high_27_bit_or_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        // unsetting 3 tile bits as NPU5 only uses 3 bits for tile selection
        let patch_addr_unset_tile = sym_val.wrapping_add(addend as u64) as u32 & !0xE0_0000u32;
        let patch_addr = (patch_addr_unset_tile >> 4) & (0x7FFF_FFFF >> 4); // only [30:4]
        let v = rd64(target_addr);
        wr64(target_addr, v | ((patch_addr as u64) << 37)); // set [64:37]
    }
    Ok(())
}

/// vpux_loader.cpp:413-423.
fn vpu_32_or_lo_19_lsb_21_rshift_2_relocation(
    target_addr: *mut u8,
    target_sym: &Sym64,
    addend: i64,
) -> Result<(), LoaderError> {
    let sym_val = target_sym.st_value;
    unsafe {
        let patch_addr = (sym_val.wrapping_add(addend as u64) as u32 & LO_21_BIT_MASK) >> 2;
        let v = rd32(target_addr);
        wr32(target_addr, (v & !(LO_21_BIT_MASK >> 2)) | patch_addr);
    }
    Ok(())
}

/// relocationMap (vpux_loader.cpp:452-480).
fn relocation_func(rel_type: u32) -> Option<RelocationFunc> {
    Some(match rel_type {
        crate::elf::R_VPU_64 => vpu_64_bit_relocation,
        R_VPU_16_SUM => vpu_16_bit_sum_relocation,
        R_VPU_64_MULT => vpu_64_bit_mult_relocation,
        R_VPU_64_MULT_SUB => vpu_64_bit_mult_sub_relocation,
        R_VPU_64_OR => vpu_64_bit_or_relocation,
        R_VPU_DISP40_RTM => vpu_disp40_rtm_relocation,
        R_VPU_64_LSHIFT => vpu_64_bit_lshift_relocation,
        R_VPU_32 => vpu_32_bit_relocation,
        R_VPU_32_RTM => vpu_32_bit_rtm_relocation,
        R_VPU_32_SUM => vpu_32_bit_sum_relocation,
        R_VPU_32_MULTICAST_BASE => vpu_32_multicast_base_relocation,
        R_VPU_32_MULTICAST_BASE_SUB => vpu_32_multicast_base_sub_relocation,
        R_VPU_DISP28_MULTICAST_OFFSET => vpu_disp28_multicast_offset_relocation,
        R_VPU_DISP4_MULTICAST_OFFSET_CMP => vpu_disp4_multicast_offset_relocation,
        R_VPU_LO_21 => vpu_lo_21_bit_relocation,
        R_VPU_LO_21_SUM => vpu_lo_21_bit_sum_relocation,
        R_VPU_LO_21_MULTICAST_BASE => vpu_lo_21_bit_multicast_base_relocation,
        R_VPU_16_LSB_21_RSHIFT_5 => vpu_16_bit_lsb_21_rshift_5_relocation,
        R_VPU_LO_21_RSHIFT_4 => vpu_lo_21_bit_rshift_4_relocation,
        R_VPU_CMX_LOCAL_RSHIFT_5 => vpu_cmx_local_rshift_5_relocation,
        R_VPU_32_BIT_OR_B21_B26_UNSET => vpu_32_bit_or_b21_b26_unset_relocation,
        R_VPU_64_BIT_OR_B21_B26_UNSET => vpu_64_bit_or_b21_b26_unset_relocation,
        R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_16 => vpu_16_bit_lsb_21_rshift_5_lshift_16_relocation,
        R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_CUSTOM => {
            vpu_16_bit_lsb_21_rshift_5_lshift_custom_relocation
        }
        R_VPU_32_BIT_OR_B21_B26_UNSET_HIGH_16 => vpu_32_bit_or_b21_b26_unset_high_16_relocation,
        R_VPU_32_BIT_OR_B21_B26_UNSET_LOW_16 => vpu_32_bit_or_b21_b26_unset_low_16_relocation,
        R_VPU_HIGH_27_BIT_OR => vpu_high_27_bit_or_relocation,
        R_VPU_32_OR_LO_19_LSB_21_RSHIFT_2 => vpu_32_or_lo_19_lsb_21_rshift_2_relocation,
        _ => return None,
    })
}

/// relocationSizeMap (vpux_loader.cpp:482-510).
fn relocation_size(rel_type: u32) -> Option<u8> {
    Some(match rel_type {
        crate::elf::R_VPU_64 => 8,
        R_VPU_16_SUM => 2,
        R_VPU_64_MULT => 8,
        R_VPU_64_MULT_SUB => 8,
        R_VPU_64_OR => 8,
        R_VPU_DISP40_RTM => 8,
        R_VPU_64_LSHIFT => 8,
        R_VPU_32 => 4,
        R_VPU_32_RTM => 4,
        R_VPU_32_SUM => 4,
        R_VPU_32_MULTICAST_BASE => 4,
        R_VPU_32_MULTICAST_BASE_SUB => 4,
        R_VPU_DISP28_MULTICAST_OFFSET => 4,
        R_VPU_DISP4_MULTICAST_OFFSET_CMP => 4,
        R_VPU_LO_21 => 4,
        R_VPU_LO_21_SUM => 4,
        R_VPU_LO_21_MULTICAST_BASE => 4,
        R_VPU_16_LSB_21_RSHIFT_5 => 4,
        R_VPU_LO_21_RSHIFT_4 => 4,
        R_VPU_CMX_LOCAL_RSHIFT_5 => 4,
        R_VPU_32_BIT_OR_B21_B26_UNSET => 4,
        R_VPU_64_BIT_OR_B21_B26_UNSET => 8,
        R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_16 => 4,
        R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_CUSTOM => 4,
        R_VPU_32_BIT_OR_B21_B26_UNSET_HIGH_16 => 2,
        R_VPU_32_BIT_OR_B21_B26_UNSET_LOW_16 => 2,
        R_VPU_HIGH_27_BIT_OR => 8,
        R_VPU_32_OR_LO_19_LSB_21_RSHIFT_2 => 4,
        _ => return None,
    })
}

// --- DMA relocations (loader/src/relocations.cpp) -------------------------------

type DmaRelocationFunc = fn(*mut u8, &DmaSymbolEntry, i64) -> Result<(), LoaderError>;

/// dmaRelocationMap (vpux_loader.cpp:512-516).
fn dma_relocation_func(rel_type: u32) -> Option<DmaRelocationFunc> {
    Some(match rel_type {
        R_VPU_DMA_TASK_INPUT => dma_task_input_relocation,
        R_VPU_DMA_TASK_OUTPUT => dma_task_output_relocation,
        R_VPU_DMA_TASK_INPUT_BIT => dma_task_input_bit_relocation,
        R_PU_DMA_TASK_OUTPUT_BIT => dma_task_output_bit_relocation,
        _ => return None,
    })
}

/// dmaRelocationSizeMap (vpux_loader.cpp:518-522).
fn dma_relocation_size(rel_type: u32) -> Option<u8> {
    match rel_type {
        R_VPU_DMA_TASK_INPUT
        | R_VPU_DMA_TASK_OUTPUT
        | R_VPU_DMA_TASK_INPUT_BIT
        | R_PU_DMA_TASK_OUTPUT_BIT => Some(192),
        _ => None,
    }
}

/// relocations::reduceDmaDims (relocations.cpp:18-57).
fn reduce_dma_dims(
    dma_shapes: &[u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    dma_strides: &[u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    dma_size: u32,
    reduced_dma_shapes: &mut [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    reduced_dma_strides: &mut [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
) {
    let mut continous_size = dma_size;
    let mut non_continous_dim_found = false;
    let mut reduced_dim = 0usize;
    // Aggregate total compact size until first non-compact dimension is found.
    for dim in 0..DMA_SYMBOL_MAX_TENSOR_DIMENSIONS {
        if reduced_dim >= DMA_SYMBOL_MAX_TENSOR_DIMENSIONS {
            break;
        }
        let current_size = dma_shapes[dim];
        let current_stride = dma_strides[dim];
        if non_continous_dim_found {
            reduced_dma_strides[reduced_dim] = current_stride.wrapping_mul(dma_size);
            reduced_dma_shapes[reduced_dim] = current_size;
            reduced_dim += 1;
            continue;
        }
        if current_stride.wrapping_mul(dma_size) != continous_size {
            reduced_dma_strides[reduced_dim] = dma_size;
            reduced_dma_shapes[reduced_dim] = continous_size;
            reduced_dim += 1;
            reduced_dma_strides[reduced_dim] = current_stride.wrapping_mul(dma_size);
            reduced_dma_shapes[reduced_dim] = current_size;
            reduced_dim += 1;
            non_continous_dim_found = true;
            continue;
        }
        continous_size = continous_size.wrapping_mul(current_size);
    }

    if reduced_dim == 0 {
        reduced_dma_shapes[0] = continous_size;
        reduced_dma_strides[0] = dma_size;
    }
}

/// relocations::calculateDmaAddress (relocations.cpp:59-66).
fn calculate_dma_address(
    mut address: u64,
    tile_offsets: &[u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    strides: &[u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    dma_size: u32,
) -> u64 {
    for idx in 0..DMA_SYMBOL_MAX_TENSOR_DIMENSIONS {
        address = address.wrapping_add((tile_offsets[idx] as u64).wrapping_mul(
            (strides[idx] as u64).wrapping_mul(dma_size as u64),
        ));
    }
    address
}

/// relocations::calculateDmaBitAddress (relocations.cpp:114-124).
fn calculate_dma_bit_address(
    address: u64,
    tile_offsets: &[u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    strides: &[u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    dma_size: u32,
) -> Result<u64, LoaderError> {
    let mut bit_offset: u64 = 0;
    for idx in 0..DMA_SYMBOL_MAX_TENSOR_DIMENSIONS {
        bit_offset = bit_offset.wrapping_add((tile_offsets[idx] as u64).wrapping_mul(
            (strides[idx] as u64).wrapping_mul(dma_size as u64),
        ));
    }
    if bit_offset % 8 != 0 {
        return Err(err(ErrorKind::Reloc, "DMA relocation offset is not byte aligned"));
    }
    Ok(address + (bit_offset / 8))
}

/// relocations::dmaTaskInputRelocation (relocations.cpp:68-89).
fn dma_task_input_relocation(
    target_addr: *mut u8,
    sym: &DmaSymbolEntry,
    _addend: i64,
) -> Result<(), LoaderError> {
    let dma_task = unsafe { &mut *(target_addr as *mut DmaDescriptor) };

    let mut reduced_shapes = [1u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS];
    let mut reduced_strides = [0u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS];

    reduce_dma_dims(&sym.dma_shapes, &sym.dma_strides, sym.dma_size, &mut reduced_shapes, &mut reduced_strides);
    let start_address = calculate_dma_address(sym.address, &sym.tile_offsets, &sym.strides, sym.dma_size);

    dma_task.width.src = reduced_shapes[0];
    dma_task.dim_size_1.src = if reduced_shapes[1] != 0 { reduced_shapes[1] - 1 } else { 0 };
    dma_task.dim_size_2.src = if reduced_shapes[2] != 0 { reduced_shapes[2] - 1 } else { 0 };
    dma_task.dim_size_src_3 = if reduced_shapes[3] != 0 { (reduced_shapes[3] - 1) as u16 } else { 0 };
    dma_task.dim_size_src_4 = if reduced_shapes[4] != 0 { (reduced_shapes[4] - 1) as u16 } else { 0 };
    dma_task.dim_size_src_5 = if reduced_shapes[5] != 0 { (reduced_shapes[5] - 1) as u16 } else { 0 };
    dma_task.stride_src_1 = reduced_strides[1];
    dma_task.stride_src_2 = reduced_strides[2];
    dma_task.stride_src_3 = reduced_strides[3];
    dma_task.stride_src_4 = reduced_strides[4];
    dma_task.stride_src_5 = reduced_strides[5];
    dma_task.src_offsetof = start_address;
    Ok(())
}

/// relocations::dmaTaskOutputRelocation (relocations.cpp:91-112).
fn dma_task_output_relocation(
    target_addr: *mut u8,
    sym: &DmaSymbolEntry,
    _addend: i64,
) -> Result<(), LoaderError> {
    let dma_task = unsafe { &mut *(target_addr as *mut DmaDescriptor) };

    let mut reduced_shapes = [1u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS];
    let mut reduced_strides = [0u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS];

    reduce_dma_dims(&sym.dma_shapes, &sym.dma_strides, sym.dma_size, &mut reduced_shapes, &mut reduced_strides);
    let start_address = calculate_dma_address(sym.address, &sym.tile_offsets, &sym.strides, sym.dma_size);

    dma_task.width.dst = reduced_shapes[0];
    dma_task.dim_size_1.dst = if reduced_shapes[1] != 0 { reduced_shapes[1] - 1 } else { 0 };
    dma_task.dim_size_2.dst = if reduced_shapes[2] != 0 { reduced_shapes[2] - 1 } else { 0 };
    dma_task.dim_size_dst_3 = if reduced_shapes[3] != 0 { (reduced_shapes[3] - 1) as u16 } else { 0 };
    dma_task.dim_size_dst_4 = if reduced_shapes[4] != 0 { (reduced_shapes[4] - 1) as u16 } else { 0 };
    dma_task.dim_size_dst_5 = if reduced_shapes[5] != 0 { (reduced_shapes[5] - 1) as u16 } else { 0 };
    dma_task.stride_dst_1 = reduced_strides[1];
    dma_task.stride_dst_2 = reduced_strides[2];
    dma_task.stride_dst_3 = reduced_strides[3];
    dma_task.stride_dst_4 = reduced_strides[4];
    dma_task.stride_dst_5 = reduced_strides[5];
    dma_task.dst_offsetof = start_address;
    Ok(())
}

/// relocations::dmaTaskInputBitRelocation (relocations.cpp:126-152).
fn dma_task_input_bit_relocation(
    target_addr: *mut u8,
    sym: &DmaSymbolEntry,
    _addend: i64,
) -> Result<(), LoaderError> {
    let dma_task = unsafe { &mut *(target_addr as *mut DmaDescriptor) };

    let mut reduced_shapes = [1u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS];
    let mut reduced_strides = [0u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS];

    reduce_dma_dims(&sym.dma_shapes, &sym.dma_strides, sym.dma_size, &mut reduced_shapes, &mut reduced_strides);
    let start_address = calculate_dma_bit_address(sym.address, &sym.tile_offsets, &sym.strides, sym.dma_size)?;

    if reduced_shapes[0] % 8 != 0 {
        return Err(err(ErrorKind::Reloc, "DMA relocation width is not byte aligned"));
    }
    for stride_idx in 1..reduced_strides.len() {
        if reduced_strides[stride_idx] % 8 != 0 {
            return Err(err(ErrorKind::Reloc, "DMA relocation stride is not byte aligned"));
        }
    }

    dma_task.width.src = reduced_shapes[0] / 8;
    dma_task.dim_size_1.src = if reduced_shapes[1] != 0 { reduced_shapes[1] - 1 } else { 0 };
    dma_task.dim_size_2.src = if reduced_shapes[2] != 0 { reduced_shapes[2] - 1 } else { 0 };
    dma_task.dim_size_src_3 = if reduced_shapes[3] != 0 { (reduced_shapes[3] - 1) as u16 } else { 0 };
    dma_task.dim_size_src_4 = if reduced_shapes[4] != 0 { (reduced_shapes[4] - 1) as u16 } else { 0 };
    dma_task.dim_size_src_5 = if reduced_shapes[5] != 0 { (reduced_shapes[5] - 1) as u16 } else { 0 };
    dma_task.stride_src_1 = reduced_strides[1] / 8;
    dma_task.stride_src_2 = reduced_strides[2] / 8;
    dma_task.stride_src_3 = reduced_strides[3] / 8;
    dma_task.stride_src_4 = reduced_strides[4] / 8;
    dma_task.stride_src_5 = reduced_strides[5] / 8;
    dma_task.src_offsetof = start_address;
    Ok(())
}

/// relocations::dmaTaskOutputBitRelocation (relocations.cpp:154-180).
fn dma_task_output_bit_relocation(
    target_addr: *mut u8,
    sym: &DmaSymbolEntry,
    _addend: i64,
) -> Result<(), LoaderError> {
    let dma_task = unsafe { &mut *(target_addr as *mut DmaDescriptor) };

    let mut reduced_shapes = [1u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS];
    let mut reduced_strides = [0u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS];

    reduce_dma_dims(&sym.dma_shapes, &sym.dma_strides, sym.dma_size, &mut reduced_shapes, &mut reduced_strides);
    let start_address = calculate_dma_bit_address(sym.address, &sym.tile_offsets, &sym.strides, sym.dma_size)?;

    if reduced_shapes[0] % 8 != 0 {
        return Err(err(ErrorKind::Reloc, "DMA relocation width is not byte aligned"));
    }
    for stride_idx in 1..reduced_strides.len() {
        if reduced_strides[stride_idx] % 8 != 0 {
            return Err(err(ErrorKind::Reloc, "DMA relocation stride is not byte aligned"));
        }
    }

    dma_task.width.dst = reduced_shapes[0] / 8;
    dma_task.dim_size_1.dst = if reduced_shapes[1] != 0 { reduced_shapes[1] - 1 } else { 0 };
    dma_task.dim_size_2.dst = if reduced_shapes[2] != 0 { reduced_shapes[2] - 1 } else { 0 };
    dma_task.dim_size_dst_3 = if reduced_shapes[3] != 0 { (reduced_shapes[3] - 1) as u16 } else { 0 };
    dma_task.dim_size_dst_4 = if reduced_shapes[4] != 0 { (reduced_shapes[4] - 1) as u16 } else { 0 };
    dma_task.dim_size_dst_5 = if reduced_shapes[5] != 0 { (reduced_shapes[5] - 1) as u16 } else { 0 };
    dma_task.stride_dst_1 = reduced_strides[1] / 8;
    dma_task.stride_dst_2 = reduced_strides[2] / 8;
    dma_task.stride_dst_3 = reduced_strides[3] / 8;
    dma_task.stride_dst_4 = reduced_strides[4] / 8;
    dma_task.stride_dst_5 = reduced_strides[5] / 8;
    dma_task.dst_offsetof = start_address;
    Ok(())
}

// --- Reader (core/include/vpux_elf/reader.hpp) ----------------------------------
//
// Judgment call: the C++ Section class hands out pointers into the accessor's
// memory; the Rust port is index-based (get_shdr/get_entries_num/get_data all
// take a section index and return owned values) to avoid self-borrowing in
// VpuxLoader. get_data returns a copy of the entries — the C++ loader makes a
// "deliberate copy" of every symbol it relocates anyway (vpux_loader.cpp:1160,
// :1307).

pub struct Reader {
    accessor: Box<dyn AccessManager>,
    ehdr: Ehdr64,
    shdrs: Vec<Shdr64>,
    section_names: Vec<u8>,
}

impl Reader {
    /// Reader(BufferManager*, AccessManager*) ctor (reader.hpp:99-166).
    pub fn new(accessor: Box<dyn AccessManager>) -> Result<Reader, LoaderError> {
        let file_size = accessor.size();

        // reader.hpp:103-104: read the ELF header.
        let mut ehdr_buf = vec![0u8; size_of::<Ehdr64>()];
        accessor.read(0, &mut ehdr_buf)?;
        let ehdr: Ehdr64 = unsafe { (ehdr_buf.as_ptr() as *const Ehdr64).read_unaligned() };

        // reader.hpp:106-107
        if ehdr.e_ident[..4] != crate::elf::ELF_MAGIC {
            return Err(err(ErrorKind::Header, "Incorrect ELF magic"));
        }
        // reader.hpp:108-109
        if size_of::<Shdr64>() as u64 != ehdr.e_shentsize as u64 {
            return Err(err(ErrorKind::Header, "Mismatch between expected and received section header size"));
        }
        // reader.hpp:110-111
        if ehdr.e_shoff < size_of::<Ehdr64>() as u64 {
            return Err(err(ErrorKind::Header, "Section table overlaps ELF header"));
        }
        // reader.hpp:112-113
        if ehdr.e_shnum == 0 {
            return Err(err(ErrorKind::Header, "No sections detected, ELF blob without sections is unsupported!"));
        }
        // reader.hpp:114-118
        let sh_entry_bytes = size_of::<Shdr64>();
        let sh_table_bytes = sh_entry_bytes * ehdr.e_shnum as usize;
        if ehdr.e_shoff > file_size as u64 || sh_table_bytes > file_size - ehdr.e_shoff as usize {
            return Err(err(ErrorKind::Header, "Section table exceeds whole ELF file size"));
        }
        // reader.hpp:119-122
        if ehdr.e_shstrndx == SHN_UNDEF as u16 {
            return Err(err(ErrorKind::Header, "Section name string table index is undefined"));
        }
        if ehdr.e_shstrndx as usize >= ehdr.e_shnum as usize {
            return Err(err(ErrorKind::Header, "Section name index exceeds section table"));
        }

        // reader.hpp:124-126: read the section header table.
        let mut shdr_buf = vec![0u8; sh_table_bytes];
        accessor.read(ehdr.e_shoff as usize, &mut shdr_buf)?;
        let mut shdrs = Vec::with_capacity(ehdr.e_shnum as usize);
        for i in 0..ehdr.e_shnum as usize {
            let p = unsafe { shdr_buf.as_ptr().add(i * sh_entry_bytes) };
            shdrs.push(unsafe { (p as *const Shdr64).read_unaligned() });
        }

        // reader.hpp:128-166
        let mut section_names = Vec::new();
        let shstrndx = ehdr.e_shstrndx as usize;
        {
            let sec_names_section = &shdrs[shstrndx];
            let sec_name_size = sec_names_section.sh_size as usize;
            let sec_names_offset = sec_names_section.sh_offset as usize;

            // reader.hpp:133-136
            if sec_names_section.sh_type != crate::elf::SHT_STRTAB {
                return Err(err(ErrorKind::Header, "Section name table has invalid type"));
            }
            if sec_name_size < 1 {
                return Err(err(ErrorKind::Header, "Section name table must contain at least a null terminator"));
            }
            // reader.hpp:138-140
            if sec_names_offset > file_size || sec_name_size > file_size - sec_names_offset {
                return Err(err(ErrorKind::Header, "Section name size exceeds buffer size"));
            }

            section_names.resize(sec_name_size, 0);
            accessor.read(sec_names_offset, &mut section_names)?;
            // reader.hpp:145-146
            if section_names.first() != Some(&0) {
                return Err(err(ErrorKind::Header, "Section name table must start with a null terminator"));
            }
        }

        let number_of_sections = ehdr.e_shnum as usize;

        // validateNoSectionsOverlap (reader.hpp:205-247).
        let mut sorted_ranges: Vec<(usize, usize)> = Vec::with_capacity(number_of_sections); // {endOffset, secIdx}
        for i in 0..number_of_sections {
            let sec_header = &shdrs[i];
            let section_alignment = normalize_alignment(sec_header.sh_addralign);
            if !is_power_of_two(section_alignment) {
                return Err(err(ErrorKind::Section, "Section alignment is not a power of 2"));
            }
            // TODO: E#220889 (reader.hpp:217)
            if sec_header.sh_offset == 0 || sec_header.sh_size == 0 {
                continue;
            }
            let section_offset = sec_header.sh_offset as usize;
            let section_size = sec_header.sh_size as usize;
            if section_offset > file_size {
                return Err(err(ErrorKind::Range, "Section offset is greater than the file itself"));
            }
            if section_size > file_size - section_offset {
                return Err(err(ErrorKind::Range, "Section read would go over end of file"));
            }
            sorted_ranges.push((section_offset + section_size, i));
        }
        sorted_ranges.sort();
        for i in 0..sorted_ranges.len().saturating_sub(1) {
            let end_current = sorted_ranges[i].0;
            let next_idx = sorted_ranges[i + 1].1;
            let next_offset = shdrs[next_idx].sh_offset as usize;
            if end_current > next_offset {
                return Err(err(ErrorKind::Range, "Section overlaps next section"));
            }
        }

        // reader.hpp:153-165: per-section name checks.
        for sec_header in &shdrs {
            let name_offset = sec_header.sh_name as usize;
            if name_offset >= section_names.len() {
                return Err(err(ErrorKind::Header, "Section name offset exceeds section name table"));
            }
            let rest = &section_names[name_offset..];
            if !rest.contains(&0) {
                return Err(err(ErrorKind::Header, "Section name is not null-terminated within section name table"));
            }
        }

        Ok(Reader {
            accessor,
            ehdr,
            shdrs,
            section_names,
        })
    }

    /// getSectionsNum (reader.hpp:173-182).
    pub fn get_sections_num(&self) -> usize {
        self.ehdr.e_shnum as usize
    }

    /// Section::getHeader (reader.hpp:40-42) via Reader::getSection
    /// (reader.hpp:184-188, RangeError on bad index).
    pub fn get_shdr(&self, index: usize) -> Result<Shdr64, LoaderError> {
        if index >= self.shdrs.len() {
            return Err(err(ErrorKind::Range, "Section index out of section number"));
        }
        Ok(self.shdrs[index])
    }

    /// Section::getName (reader.hpp:53-55).
    pub fn section_name(&self, index: usize) -> Result<&str, LoaderError> {
        let shdr = self.get_shdr(index)?;
        let name_offset = shdr.sh_name as usize;
        if name_offset >= self.section_names.len() {
            return Ok("");
        }
        let rest = &self.section_names[name_offset..];
        let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        Ok(std::str::from_utf8(&rest[..end]).unwrap_or(""))
    }

    /// Section::getEntriesNum<T> (reader.hpp:44-51).
    fn get_entries_num<T>(&self, index: usize) -> Result<usize, LoaderError> {
        let shdr = self.get_shdr(index)?;
        if shdr.sh_entsize != size_of::<T>() as u64 {
            return Err(err(ErrorKind::Section, "sh_entsize does not match expected entry type size"));
        }
        if shdr.sh_size % size_of::<T>() as u64 != 0 {
            return Err(err(ErrorKind::Section, "section size is not divisible by expected entry type size"));
        }
        Ok((shdr.sh_size / size_of::<T>() as u64) as usize)
    }

    /// Section::getData<T> (reader.hpp:60-66): reads the typed entries out of
    /// the section data (owned copies; see the module-level note).
    fn get_data<T: Copy>(&self, index: usize) -> Result<Vec<T>, LoaderError> {
        let shdr = self.get_shdr(index)?;
        if !has_memory_footprint(shdr.sh_type) {
            // reader.hpp:74-79: these carry no data in the file; the C++
            // getData would hand back a nullptr cast.
            return Ok(Vec::new());
        }
        let size = shdr.sh_size as usize;
        let mut buf = vec![0u8; size];
        self.accessor.read(shdr.sh_offset as usize, &mut buf)?;
        Ok(buf
            .chunks_exact(size_of::<T>())
            .map(|c| unsafe { (c.as_ptr() as *const T).read_unaligned() })
            .collect())
    }

    /// Section::getDataBuffer(cpuOnlyAccess) (reader.hpp:71-87).
    fn get_data_buffer(
        &self,
        bm: &dyn BufferManager,
        index: usize,
        cpu_only_access: bool,
    ) -> Result<Option<ManagedBuffer>, LoaderError> {
        let shdr = self.get_shdr(index)?;
        // SHT_NOBITS can have a size greater than the file; CMX_METADATA /
        // CMX_WORKSPACE do not contain data in the binary file.
        if !matches!(
            shdr.sh_type,
            SHT_NOBITS | crate::elf::VPU_SHT_CMX_METADATA | crate::elf::VPU_SHT_CMX_WORKSPACE
        ) {
            let section_alignment = normalize_alignment(shdr.sh_addralign);
            return Ok(Some(self.accessor.read_internal(
                bm,
                shdr.sh_offset as usize,
                &BufferSpecs::new(
                    section_alignment,
                    shdr.sh_size,
                    if cpu_only_access { 0 } else { shdr.sh_flags },
                ),
            )?));
        }
        Ok(None)
    }
}

// --- DeviceBufferContainer (loader/src/device_buffer_container.cpp) -------------

/// device_buffer_container.hpp:20-64. The C++ BufferMap is an unordered_map;
/// the Rust port uses BTreeMap for deterministic iteration (the C++ iteration
// order is unspecified and the loops are order-insensitive).
pub struct DeviceBufferContainer {
    buffer_map: BTreeMap<usize, BufferInfo>,
}

/// DeviceBufferContainer::BufferInfo (device_buffer_container.hpp:25-28).
pub struct BufferInfo {
    pub buffer: Option<ManagedBuffer>,
    pub details: BufferDetails,
}

impl Default for DeviceBufferContainer {
    fn default() -> Self {
        DeviceBufferContainer {
            buffer_map: BTreeMap::new(),
        }
    }
}

impl DeviceBufferContainer {
    /// buildAllocatedDeviceBuffer (device_buffer_container.cpp:39-41).
    fn build_allocated_device_buffer(
        bm: &dyn BufferManager,
        specs: BufferSpecs,
    ) -> Result<ManagedBuffer, LoaderError> {
        ManagedBuffer::allocated_new(bm, specs)
    }

    /// safeInitBufferInfoAtIndex (device_buffer_container.cpp:43-47).
    pub fn safe_init_buffer_info_at_index(&mut self, index: usize) -> Result<&mut BufferInfo, LoaderError> {
        if self.has_buffer_info_at_index(index) {
            return Err(err(ErrorKind::Runtime, "BufferInfo already exists at requested index"));
        }
        self.buffer_map.insert(
            index,
            BufferInfo {
                buffer: None,
                details: BufferDetails::default(),
            },
        );
        Ok(self.buffer_map.get_mut(&index).unwrap())
    }

    /// getBufferInfoFromIndex (device_buffer_container.cpp:49-51): C++ .at()
    /// throws when the index is absent.
    pub fn get_buffer_info_from_index(&self, index: usize) -> Result<&BufferInfo, LoaderError> {
        self.buffer_map
            .get(&index)
            .ok_or_else(|| err(ErrorKind::Range, format!("BufferInfo not found at index {index}")))
    }

    pub fn get_buffer_info_from_index_mut(&mut self, index: usize) -> Result<&mut BufferInfo, LoaderError> {
        self.buffer_map
            .get_mut(&index)
            .ok_or_else(|| err(ErrorKind::Range, format!("BufferInfo not found at index {index}")))
    }

    /// hasBufferInfoAtIndex (device_buffer_container.cpp:53-55).
    pub fn has_buffer_info_at_index(&self, index: usize) -> bool {
        self.buffer_map.contains_key(&index)
    }

    /// getBufferInfoCount (device_buffer_container.cpp:57-59).
    pub fn get_buffer_info_count(&self) -> usize {
        self.buffer_map.len()
    }

    /// getBuffersAsVector (device_buffer_container.cpp:61-68). The C++
    /// unconditionally dereferences mBuffer; entries without a buffer are
    /// skipped here instead of crashing.
    pub fn get_buffers_as_vector(&self) -> Vec<DeviceBuffer> {
        self.buffer_map
            .values()
            .filter_map(|info| info.buffer.as_ref().map(|b| b.get_buffer()))
            .collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&usize, &BufferInfo)> {
        self.buffer_map.iter()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&usize, &mut BufferInfo)> {
        self.buffer_map.iter_mut()
    }
}

// --- VPUXLoader (loader/src/vpux_loader.cpp) -------------------------------------

/// The loader Action enum (vpux_loader.hpp:46-55).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Action {
    None,
    AllocateAndLoad,
    Allocate,
    Relocate,
    RegisterUserIO,
    RegisterNetworkMetadata,
    RegisterVersionInfo,
    Error,
}

/// actionMap (vpux_loader.cpp:427-450).
fn action_for(section_type: u32) -> Option<Action> {
    Some(match section_type {
        crate::elf::SHT_NULL => Action::None,
        crate::elf::SHT_PROGBITS => Action::AllocateAndLoad,
        crate::elf::SHT_SYMTAB => Action::RegisterUserIO,
        crate::elf::SHT_STRTAB => Action::None,
        crate::elf::SHT_RELA => Action::Relocate,
        SHT_HASH => Action::Error,
        SHT_DYNAMIC => Action::Error,
        crate::elf::SHT_NOTE => Action::None,
        SHT_NOBITS => Action::Allocate,
        SHT_REL => Action::Error,
        SHT_SHLIB => Action::Error,
        SHT_DYNSYM => Action::Error,
        crate::elf::VPU_SHT_NETDESC => Action::None,
        crate::elf::VPU_SHT_PROF => Action::None,
        crate::elf::VPU_SHT_CMX_METADATA => Action::None,
        crate::elf::VPU_SHT_CMX_WORKSPACE => Action::None,
        crate::elf::VPU_SHT_PLATFORM_INFO => Action::None,
        crate::elf::VPU_SHT_PERF_METRICS => Action::None,
        crate::elf::VPU_SHT_COMPILER_HASH => Action::None,
        crate::elf::VPU_SHT_DMA_SYMBOLS => Action::None,
        crate::elf::VPU_SHT_COMPATIBILITY_STRING => Action::None,
        crate::elf::VPU_SHT_HPI => Action::AllocateAndLoad,
        _ => return None,
    })
}

/// The symtabs a relocation section can resolve against: either a section in
/// the ELF or the runtime symtab supplied by the user (VPU_RT_SYMTAB,
/// vpux_loader.cpp:1078-1092 / 1210-1224).
enum SymTabs {
    Runtime,
    Section(Vec<Sym64>),
}

impl SymTabs {
    fn get(&self, idx: usize) -> Option<Sym64> {
        match self {
            // The Runtime arm is resolved against m_runtimeSymTabs by the
            // caller (the lambda captures it).
            SymTabs::Runtime => None,
            SymTabs::Section(v) => v.get(idx).copied(),
        }
    }
}

pub struct VpuxLoader {
    buffer_manager: Arc<dyn BufferManager>,
    reader: Reader,
    /// DeviceBufferContainer m_inferBufferContainer (vpux_loader.hpp:108).
    infer_buffer_container: DeviceBufferContainer,
    /// DeviceBufferContainer m_backupBufferContainer (vpux_loader.hpp:109).
    backup_buffer_container: DeviceBufferContainer,
    runtime_sym_tabs: Vec<Sym64>,
    relocation_section_indexes: Vec<usize>,
    jit_relocations: Vec<usize>,
    user_inputs_descriptors: Vec<DeviceBuffer>,
    user_outputs_descriptors: Vec<DeviceBuffer>,
    prof_outputs_descriptors: Vec<DeviceBuffer>,
    section_map: BTreeMap<u32, Vec<usize>>,
    explicit_allocations: bool,
    loaded: bool,
    symbol_section_types: Vec<u32>,
    inferences_may_be_run_in_parallel: bool,
    shared_scratch_buffers: Vec<usize>,
    scratch_relocations: Option<HashMap<usize, Vec<usize>>>,
}

impl VpuxLoader {
    /// VPUXLoader(AccessManager*, BufferManager*) (vpux_loader.cpp:524-565).
    /// The C++ stores the raw BufferManager*; the Rust port owns an Arc so
    /// the loader can outlive the borrows of its creator (HostParsedInference
    /// holds it behind an Arc).
    pub fn new(
        accessor: Box<dyn AccessManager>,
        buffer_manager: Arc<dyn BufferManager>,
    ) -> Result<VpuxLoader, LoaderError> {
        let mut loader = VpuxLoader {
            buffer_manager,
            reader: Reader::new(accessor)?,
            infer_buffer_container: DeviceBufferContainer::default(),
            backup_buffer_container: DeviceBufferContainer::default(),
            runtime_sym_tabs: Vec::new(),
            relocation_section_indexes: Vec::new(),
            jit_relocations: Vec::new(),
            user_inputs_descriptors: Vec::new(),
            user_outputs_descriptors: Vec::new(),
            prof_outputs_descriptors: Vec::new(),
            section_map: BTreeMap::new(),
            explicit_allocations: false,
            loaded: false,
            symbol_section_types: Vec::new(),
            inferences_may_be_run_in_parallel: true,
            shared_scratch_buffers: Vec::new(),
            scratch_relocations: None,
        };

        // Register sections (vpux_loader.cpp:540-559).
        let num_sections = loader.reader.get_sections_num();
        for section_ctr in 0..num_sections {
            let shdr = loader.reader.get_shdr(section_ctr)?;
            let section_type = shdr.sh_type;

            loader
                .section_map
                .entry(section_type)
                .or_default()
                .push(section_ctr);

            // Early fetch of IO buffer specs (vpux_loader.cpp:548-558).
            match action_for(section_type) {
                None => {
                    if section_type >= SHT_LOUSER && section_type <= SHT_HIUSER {
                        // Unrecognized Section Type in User range: warn only.
                    } else {
                        return Err(err(
                            ErrorKind::ImplausibleState,
                            "Unrecognized Section Type outside of User range",
                        ));
                    }
                }
                Some(Action::RegisterUserIO) => {
                    loader.early_fetch_io(section_ctr)?;
                }
                Some(_) => {}
            }
        }

        // Accommodate missing section due to compatibility with older ELFs
        // (vpux_loader.cpp:561-564).
        if !loader.section_map.contains_key(&crate::elf::VPU_SHT_PERF_METRICS) {
            loader
                .section_map
                .insert(crate::elf::VPU_SHT_PERF_METRICS, Vec::new());
        }

        Ok(loader)
    }

    /// Convenience ctor over an in-memory blob (DDRAccessManager).
    pub fn from_blob(
        blob: Vec<u8>,
        buffer_manager: Arc<dyn BufferManager>,
    ) -> Result<VpuxLoader, LoaderError> {
        Self::new(Box::new(DdrAccessManager::new(blob)), buffer_manager)
    }

    /// VPUXLoader::load (vpux_loader.cpp:687-877).
    pub fn load(
        &mut self,
        runtime_sym_tabs: &[Sym64],
        _sym_tab_override_mode: bool, // unused in the C++ body too
        symbol_section_types: &[u32],
        explicit_allocations: bool,
    ) -> Result<(), LoaderError> {
        // vpux_loader.cpp:689
        if self.loaded {
            return Err(err(ErrorKind::Sequence, "Sections were previously loaded."));
        }

        self.runtime_sym_tabs = runtime_sym_tabs.to_vec();
        self.symbol_section_types = symbol_section_types.to_vec();
        self.explicit_allocations = explicit_allocations;

        let num_sections = self.reader.get_sections_num();

        self.relocation_section_indexes.reserve(num_sections);
        self.jit_relocations.reserve(2);

        for section_ctr in 0..num_sections {
            let section_header = self.reader.get_shdr(section_ctr)?;
            let section_type = section_header.sh_type;

            // vpux_loader.cpp:709-720
            let action = match action_for(section_type) {
                None => {
                    if section_type >= SHT_LOUSER && section_type <= SHT_HIUSER {
                        // Unrecognized Section Type in User range: warn only.
                        Action::None
                    } else {
                        return Err(err(
                            ErrorKind::ImplausibleState,
                            "Unrecognized Section Type outside of User range",
                        ));
                    }
                }
                Some(a) => a,
            };

            let mut section_flags = section_header.sh_flags;

            match action {
                // vpux_loader.cpp:730-776
                Action::AllocateAndLoad => {
                    let is_allocateable = section_flags & crate::elf::SHF_ALLOC != 0;
                    if self.explicit_allocations && !is_allocateable {
                        continue; // C++ break
                    }

                    // Shared condition 3 (relocation targets) is checked after
                    // all relocation sections are registered — see
                    // updateSharedBuffers below.
                    let infer_buffer_info = self
                        .infer_buffer_container
                        .safe_init_buffer_info_at_index(section_ctr)?;
                    infer_buffer_info.details.has_data = true;

                    // Sections written by an NPU core (SHF_WRITE) are not
                    // shareable between loader instances of a clone tree.
                    infer_buffer_info.details.is_shared = (section_flags & crate::elf::SHF_WRITE) == 0;
                    infer_buffer_info.details.is_processed = false;
                }

                // vpux_loader.cpp:778-819
                Action::Allocate => {
                    let is_allocateable = section_flags & crate::elf::SHF_ALLOC != 0;
                    if (self.explicit_allocations && !is_allocateable) || is_network_io(section_flags) {
                        continue; // C++ break
                    }

                    let section_size = section_header.sh_size;
                    let section_alignment = normalize_alignment(section_header.sh_addralign);

                    // NOBITS sections with SHF_WRITE unset are allowed for
                    // compatibility with old blobs (vpux_loader.cpp:789-796).

                    if !self.inferences_may_be_run_in_parallel {
                        section_flags |= SHARABLE_BUFFER_ENABLED; // vpux_loader.cpp:798-800
                    }

                    let infer_buffer_info = self
                        .infer_buffer_container
                        .safe_init_buffer_info_at_index(section_ctr)?;
                    let buffer = DeviceBufferContainer::build_allocated_device_buffer(
                        self.buffer_manager.as_ref(),
                        BufferSpecs::new(section_alignment, section_size, section_flags),
                    )?;

                    if buffer.get_buffer().vpu_addr() == 0 {
                        // Driver did share scratch and returned an empty
                        // allocation that is to be updated later
                        // (vpux_loader.cpp:806-810).
                        self.shared_scratch_buffers.push(section_ctr);
                    }

                    infer_buffer_info.buffer = Some(buffer);
                    infer_buffer_info.details.has_data = false;
                    infer_buffer_info.details.is_shared = false;
                    infer_buffer_info.details.is_processed = true;
                }

                // vpux_loader.cpp:821-836
                Action::Relocate => {
                    // Trigger read of section data so that after load
                    // completes the AccessManager can be safely deleted; do it
                    // for both JIT and non-JIT relocations as the latter may
                    // be delayed to post-load when scratch sharing is enabled.
                    self.reader.get_data::<u8>(section_ctr)?;

                    if section_flags & VPU_SHF_JIT != 0 {
                        self.jit_relocations.push(section_ctr);
                    } else {
                        self.relocation_section_indexes.push(section_ctr);
                    }
                }

                // vpux_loader.cpp:838-841
                Action::Error => {
                    return Err(err(ErrorKind::Section, "Unexpected section type"));
                }

                // vpux_loader.cpp:843-848
                Action::RegisterUserIO => {
                    self.reader.get_data::<u8>(section_ctr)?;
                }

                // vpux_loader.cpp:849-851
                Action::None => {}

                _ => {
                    // vpux_loader.cpp:853-856 (default arm)
                    return Err(err(
                        ErrorKind::ImplausibleState,
                        "Unrecognized Section Type outside of User range",
                    ));
                }
            }
        }

        // Now that all relocation sections are known, check shared condition 3
        // (vpux_loader.cpp:860-862).
        let relocation_indexes = self.relocation_section_indexes.clone();
        self.update_shared_buffers(&relocation_indexes)?;
        let jit = self.jit_relocations.clone();
        self.update_shared_buffers(&jit)?;

        // Load actual buffers for the first time (vpux_loader.cpp:864-865).
        self.load_buffers()?;

        if !self.shared_scratch_buffers.is_empty() {
            self.cache_scratch_relocations()?; // vpux_loader.cpp:867-869
        }

        self.apply_relocations(&relocation_indexes, false)?; // vpux_loader.cpp:871

        // vpux_loader.cpp:876
        self.loaded = true;
        Ok(())
    }

    /// VPUXLoader::getEntry (vpux_loader.cpp:644-668). The C++ returns the
    /// shared_ptr<ManagedBuffer>; the Rust port returns its DeviceBuffer.
    pub fn get_entry(&self) -> Result<DeviceBuffer, LoaderError> {
        let num_sections = self.reader.get_sections_num();

        for section_ctr in 0..num_sections {
            let shdr = self.reader.get_shdr(section_ctr)?;
            if shdr.sh_type == crate::elf::SHT_SYMTAB {
                let sym_tabs_size = self.reader.get_entries_num::<Sym64>(section_ctr)?;
                let sym_tabs = self.reader.get_data::<Sym64>(section_ctr)?;

                for sym_tab in sym_tabs.iter().take(sym_tabs_size) {
                    let sym_type = elf64_st_type(sym_tab.st_info);
                    if sym_type == VPU_STT_ENTRY {
                        let sec_indx = sym_tab.st_shndx as usize;
                        let info = self
                            .infer_buffer_container
                            .get_buffer_info_from_index(sec_indx)?;
                        // C++ dereferences the (possibly null) buffer here.
                        return info
                            .buffer
                            .as_ref()
                            .map(|b| b.get_buffer())
                            .ok_or_else(|| {
                                err(ErrorKind::Range, format!("No buffer at section index {sec_indx}"))
                            });
                    }
                }
            }
        }

        Err(err(ErrorKind::ImplausibleState, "Can not continue without entry!"))
    }

    /// VPUXLoader::getHPISection (vpux_loader.cpp:670-685).
    pub fn get_hpi_section(&self) -> Result<Option<DeviceBuffer>, LoaderError> {
        let section_indexes = match self.section_map.get(&crate::elf::VPU_SHT_HPI) {
            None => return Ok(None),
            Some(v) if v.is_empty() => return Ok(None),
            Some(v) => v,
        };

        if section_indexes.len() > 1 {
            return Err(err(ErrorKind::Range, "Expected at most one VPU_SHT_HPI section."));
        }

        let section_index = section_indexes[0];
        if !self.infer_buffer_container.has_buffer_info_at_index(section_index) {
            return Err(err(
                ErrorKind::Section,
                "VPU_SHT_HPI section is not available in infer buffer container.",
            ));
        }

        let section_buffer_info = self
            .infer_buffer_container
            .get_buffer_info_from_index(section_index)?;
        let buffer = section_buffer_info
            .buffer
            .as_ref()
            .map(|b| b.get_buffer())
            .ok_or_else(|| err(ErrorKind::Access, "VPU_SHT_HPI section buffer is nullptr."))?;
        Ok(Some(buffer))
    }

    /// VPUXLoader::cacheScratchRelocations (vpux_loader.cpp:879-953).
    fn cache_scratch_relocations(&mut self) -> Result<(), LoaderError> {
        self.scratch_relocations = Some(HashMap::new());
        let relocation_indexes = self.relocation_section_indexes.clone();
        for relocation_section_idx in relocation_indexes {
            let relocations = self.reader.get_data::<Rela64>(relocation_section_idx)?;
            let num_relocs = self.reader.get_entries_num::<Rela64>(relocation_section_idx)?;

            let reloc_sec_hdr = self.reader.get_shdr(relocation_section_idx)?;

            let target_section_idx: u32;
            let reloc_sec_flags = reloc_sec_hdr.sh_flags;
            if reloc_sec_flags & crate::elf::SHF_INFO_LINK != 0 {
                target_section_idx = reloc_sec_hdr.sh_info;
            } else {
                return Err(err(ErrorKind::Reloc, "Rela section with no target section"));
            }

            // vpux_loader.cpp:896-897
            if target_section_idx == 0 || target_section_idx as usize >= self.reader.get_sections_num() {
                return Err(err(ErrorKind::Reloc, "invalid target section from rela section"));
            }

            let is_target_shared_scratch =
                self.shared_scratch_buffers.contains(&(target_section_idx as usize));

            let sym_tab_idx = reloc_sec_hdr.sh_link;
            if !(sym_tab_idx as usize) < self.reader.get_sections_num() && sym_tab_idx != VPU_RT_SYMTAB {
                return Err(err(ErrorKind::Range, "sh_link exceeds the number of entries."));
            }

            // getSymTab (vpux_loader.cpp:906-920); the RT branch sets
            // symTabEntries here.
            let (sym_tabs, sym_tab_entries) = self.get_sym_tab(sym_tab_idx, true)?;

            for reloc_idx in 0..num_relocs {
                let relocation = relocations[reloc_idx];
                let rel_sym_idx = elf64_r_sym(relocation.r_info);
                let bounds_ok = if sym_tab_idx == VPU_RT_SYMTAB {
                    (rel_sym_idx as usize) < self.runtime_sym_tabs.len()
                } else {
                    (rel_sym_idx as usize) < sym_tab_entries
                };
                if !bounds_ok {
                    return Err(err(ErrorKind::Reloc, "SymTab index out of bounds!"));
                }
                let target_symbol = match &sym_tabs {
                    SymTabs::Runtime => self.runtime_sym_tabs[rel_sym_idx as usize],
                    SymTabs::Section(v) => v[rel_sym_idx as usize],
                };
                let symbol_target_section_idx = target_symbol.st_shndx as usize;

                let is_symbol_shared_scratch =
                    self.shared_scratch_buffers.contains(&symbol_target_section_idx);

                let rel_type = elf64_r_type(relocation.r_info);
                if is_symbol_shared_scratch || is_target_shared_scratch {
                    // All scratch-based relocations must be R_VPU_64 or
                    // R_VPU_32: they are "pure" (don't depend on the target
                    // buffer content) and updateSharedScratchBuffers relies
                    // on that (vpux_loader.cpp:938-948).
                    if rel_type != crate::elf::R_VPU_64 && rel_type != R_VPU_32 {
                        return Err(err(
                            ErrorKind::Reloc,
                            "Encountered relocation type that is neither R_VPU_64, nor R_VPU_32 based on scratch",
                        ));
                    }
                    self.scratch_relocations
                        .as_mut()
                        .unwrap()
                        .entry(relocation_section_idx)
                        .or_default()
                        .push(reloc_idx);
                }
            }
        }
        Ok(())
    }

    /// The getSymTab lambda. Two flavors exist in the C++: the
    /// cacheScratchRelocations one (vpux_loader.cpp:906-920) sets
    /// symTabEntries in the VPU_RT_SYMTAB branch, the applyRelocations ones
    /// (vpux_loader.cpp:1079-1092, 1211-1224) do not. `rt_sets_entries`
    /// selects the flavor.
    fn get_sym_tab(&self, sym_tab_idx: u32, rt_sets_entries: bool) -> Result<(SymTabs, usize), LoaderError> {
        // vpux_loader.cpp:907-910 / 1080-1082 / 1212-1214
        if sym_tab_idx == VPU_RT_SYMTAB {
            let entries = if rt_sets_entries {
                self.runtime_sym_tabs.len()
            } else {
                0
            };
            return Ok((SymTabs::Runtime, entries));
        }

        let sym_tab_section_hdr = self.reader.get_shdr(sym_tab_idx as usize)?;
        let sym_tab_entries = self.reader.get_entries_num::<Sym64>(sym_tab_idx as usize)?;

        // vpux_loader.cpp:916-917 / 1088-1089 / 1220-1221
        if sym_tab_section_hdr.sh_type != crate::elf::SHT_SYMTAB {
            return Err(err(ErrorKind::Reloc, "Reloc section pointing to snon-symtab"));
        }

        Ok((SymTabs::Section(self.reader.get_data::<Sym64>(sym_tab_idx as usize)?), sym_tab_entries))
    }

    /// VPUXLoader::updateSharedBuffers (vpux_loader.cpp:955-984).
    fn update_shared_buffers(
        &mut self,
        relocation_section_indexes: &[usize],
    ) -> Result<(), LoaderError> {
        // First, exclude all relocation targets from the shared pool.
        for &relocation_section_idx in relocation_section_indexes {
            let reloc_sec_hdr = self.reader.get_shdr(relocation_section_idx)?;
            let reloc_sec_flags = reloc_sec_hdr.sh_flags;
            let target_section_idx: u32;
            if reloc_sec_flags & crate::elf::SHF_INFO_LINK != 0 {
                target_section_idx = reloc_sec_hdr.sh_info;
            } else {
                return Err(err(ErrorKind::Reloc, "Rela section with no target section"));
            }
            if target_section_idx == 0 || target_section_idx as usize >= self.reader.get_sections_num() {
                return Err(err(ErrorKind::Reloc, "invalid target section from rela section"));
            }

            // vpux_loader.cpp:974-976: throws if the buffer container has no
            // valid buffer for the relocation target by this point.
            let infer_buffer_info = self
                .infer_buffer_container
                .get_buffer_info_from_index(target_section_idx as usize)?;

            if !infer_buffer_info.details.is_processed {
                let infer_buffer_info = self
                    .infer_buffer_container
                    .get_buffer_info_from_index_mut(target_section_idx as usize)?;
                infer_buffer_info.details.is_shared = false;
            }
        }
        Ok(())
    }

    /// VPUXLoader::loadBuffers (vpux_loader.cpp:986-1027).
    fn load_buffers(&mut self) -> Result<(), LoaderError> {
        // Split borrows: reader (immutable) + the two containers (mutable).
        let bm: &dyn BufferManager = self.buffer_manager.as_ref();
        let reader = &self.reader;
        let infer = &mut self.infer_buffer_container;
        let backup = &mut self.backup_buffer_container;

        let indexes: Vec<usize> = infer.iter().map(|(i, _)| *i).collect();
        for buffer_index in indexes {
            let needs_load = {
                let info = infer.get_buffer_info_from_index(buffer_index)?;
                !info.details.is_processed
            };
            if !needs_load {
                continue;
            }

            let is_shared = infer
                .get_buffer_info_from_index(buffer_index)?
                .details
                .is_shared;

            if is_shared {
                // vpux_loader.cpp:995-997
                let buffer = reader.get_data_buffer(bm, buffer_index, false)?;
                infer.get_buffer_info_from_index_mut(buffer_index)?.buffer = buffer;
            } else {
                // vpux_loader.cpp:998-1021
                // Initialize backup buffer info.
                backup.safe_init_buffer_info_at_index(buffer_index)?;

                // Get the actual backup buffer with CPU-only access.
                let backup_buffer = reader
                    .get_data_buffer(bm, buffer_index, true)?
                    .ok_or_else(|| err(ErrorKind::Section, "section has no data buffer"))?;
                let backup_specs = backup_buffer.get_buffer_specs();
                backup.get_buffer_info_from_index_mut(buffer_index)?.buffer = Some(backup_buffer);

                // ElfBufferLockGuard on the backup buffer.
                if let Some(b) = &backup.get_buffer_info_from_index(buffer_index)?.buffer {
                    b.lock(bm);
                }

                // Explicitly allocate a new NPU-access buffer.
                let mut buffer_specs = backup_specs;
                buffer_specs.proc_flags = reader.get_shdr(buffer_index)?.sh_flags;
                let infer_buffer =
                    DeviceBufferContainer::build_allocated_device_buffer(bm, buffer_specs)?;

                let backup_size = backup
                    .get_buffer_info_from_index(buffer_index)?
                    .buffer
                    .as_ref()
                    .map(|b| b.get_buffer().size())
                    .unwrap_or(0);
                let infer_size = infer_buffer.get_buffer().size();

                if backup_size > infer_size {
                    return Err(err(
                        ErrorKind::Runtime,
                        "Mismatch between section backup size and allocated device buffer size",
                    ));
                }

                // Copy data from backup to infer buffer (loadWithLock).
                let backup_cpu = backup
                    .get_buffer_info_from_index(buffer_index)?
                    .buffer
                    .as_ref()
                    .map(|b| b.get_buffer().cpu_addr())
                    .unwrap_or(std::ptr::null_mut());
                let mut infer_buffer = infer_buffer;
                infer_buffer.load_with_lock(bm, backup_cpu, backup_size)?;

                if let Some(b) = &backup.get_buffer_info_from_index(buffer_index)?.buffer {
                    b.unlock(bm);
                }

                let backup_info = backup.get_buffer_info_from_index_mut(buffer_index)?;
                backup_info.details.has_data = true;
                backup_info.details.is_shared = true;
                backup_info.details.is_processed = true;

                infer.get_buffer_info_from_index_mut(buffer_index)?.buffer = Some(infer_buffer);
            }

            infer.get_buffer_info_from_index_mut(buffer_index)?.details.is_processed = true;
        }
        Ok(())
    }

    /// VPUXLoader::reloadNewBuffers (vpux_loader.cpp:1029-1049). Only used by
    /// the C++ clone constructors, which the Rust port omits (see module
    /// docs); kept for parity.
    fn reload_new_buffers(&mut self) -> Result<(), LoaderError> {
        let bm: &dyn BufferManager = self.buffer_manager.as_ref();
        let infer = &mut self.infer_buffer_container;
        let backup = &self.backup_buffer_container;

        let indexes: Vec<usize> = infer.iter().map(|(i, _)| *i).collect();
        for section_index in indexes {
            let info = infer.get_buffer_info_from_index(section_index)?;
            if info.details.has_data && !info.details.is_shared {
                let backup_info = backup.get_buffer_info_from_index(section_index)?;
                let backup_buffer = backup_info
                    .buffer
                    .as_ref()
                    .ok_or_else(|| err(ErrorKind::Range, "missing backup buffer"))?;
                backup_buffer.lock(bm);

                let backup_size = backup_buffer.get_buffer().size();
                let infer_size = info
                    .buffer
                    .as_ref()
                    .map(|b| b.get_buffer().size())
                    .unwrap_or(0);

                if backup_size > infer_size {
                    return Err(err(
                        ErrorKind::Runtime,
                        "Mismatch between section backup size and allocated device buffer size",
                    ));
                }
                // NOTE: the count here is the INFER size (vpux_loader.cpp:1042),
                // unlike loadBuffers which passes the backup size.
                let backup_cpu = backup_buffer.get_buffer().cpu_addr();
                let infer_info = infer.get_buffer_info_from_index_mut(section_index)?;
                if let Some(b) = infer_info.buffer.as_mut() {
                    b.load_with_lock(bm, backup_cpu, infer_size)?;
                }

                backup_buffer.unlock(bm);
            }
        }
        Ok(())
    }

    /// VPUXLoader::applyScratchRelocations (vpux_loader.cpp:1051-1176).
    fn apply_scratch_relocations(&self) -> Result<(), LoaderError> {
        let scratch_relocations = match &self.scratch_relocations {
            None => {
                return Err(err(
                    ErrorKind::Reloc,
                    "Encountered an attempt to apply scratch relocations without corresponding cache",
                ))
            }
            Some(m) => m,
        };

        for (relocation_section_idx, relocation_entries_indexes) in scratch_relocations {
            let relocations = self.reader.get_data::<Rela64>(*relocation_section_idx)?;
            let reloc_sec_hdr = self.reader.get_shdr(*relocation_section_idx)?;
            // numRelocs is computed in the C++ (vpux_loader.cpp:1064) for
            // logging; the loop below iterates the cached indexes.
            let _num_relocs = self.reader.get_entries_num::<Rela64>(*relocation_section_idx)?;

            // vpux_loader.cpp:1074-1076
            let sym_tab_idx = reloc_sec_hdr.sh_link;
            if !((sym_tab_idx as usize) < self.reader.get_sections_num() || (sym_tab_idx == VPU_RT_SYMTAB)) {
                return Err(err(ErrorKind::Range, "sh_link exceeds the number of entries."));
            }

            // vpux_loader.cpp:1079-1092 (the RT branch does NOT set entries).
            let (sym_tabs, sym_tab_entries) = self.get_sym_tab(sym_tab_idx, false)?;

            let reloc_sec_flags = reloc_sec_hdr.sh_flags;
            let target_section_idx: u32;
            if reloc_sec_flags & crate::elf::SHF_INFO_LINK != 0 {
                target_section_idx = reloc_sec_hdr.sh_info;
            } else {
                return Err(err(ErrorKind::Reloc, "Rela section with no target section"));
            }

            // vpux_loader.cpp:1106-1107
            if target_section_idx == 0 || target_section_idx as usize >= self.reader.get_sections_num() {
                return Err(err(ErrorKind::Reloc, "invalid target section from rela section"));
            }

            // vpux_loader.cpp:1112-1115
            let target_section_buf = self
                .infer_buffer_container
                .get_buffer_info_from_index(target_section_idx as usize)?
                .buffer
                .as_ref()
                .ok_or_else(|| err(ErrorKind::Range, "missing target section buffer"))?;
            target_section_buf.lock(&*self.buffer_manager);

            let target_section_addr = target_section_buf.get_buffer().cpu_addr();

            // Apply the actual relocations.
            for &reloc_idx in relocation_entries_indexes {
                let relocation = relocations[reloc_idx];

                let rel_offset = relocation.r_offset;
                if rel_offset as usize >= target_section_buf.get_buffer().size() {
                    return Err(err(ErrorKind::Reloc, "RelocOffset outside of the section size"));
                }

                let rel_sym_idx = elf64_r_sym(relocation.r_info);

                let bounds_ok = if sym_tab_idx == VPU_RT_SYMTAB {
                    (rel_sym_idx as usize) < self.runtime_sym_tabs.len()
                } else {
                    (rel_sym_idx as usize) < sym_tab_entries
                };
                if !bounds_ok {
                    return Err(err(ErrorKind::Reloc, "SymTab index out of bounds!"));
                }

                let rel_type = elf64_r_type(relocation.r_info);
                let addend = relocation.r_addend;

                let reloc_func = relocation_func(rel_type)
                    .ok_or_else(|| err(ErrorKind::Reloc, "Invalid relocation type detected"))?;

                let relocation_target_addr = unsafe { target_section_addr.add(rel_offset as usize) };

                let reloc_size = relocation_size(rel_type).ok_or_else(|| {
                    err(ErrorKind::Reloc, "Relocation type not detected in standard relocation size map")
                })?;
                if rel_offset as usize + reloc_size as usize > target_section_buf.get_buffer().size() {
                    return Err(err(ErrorKind::Reloc, "Relocation writes overflow target section buffer"));
                }

                // Deliberate copy so we don't modify the original elf.
                let mut target_symbol = match &sym_tabs {
                    SymTabs::Runtime => self.runtime_sym_tabs[rel_sym_idx as usize],
                    SymTabs::Section(v) => v[rel_sym_idx as usize],
                };
                let symbol_target_section_idx = target_symbol.st_shndx as usize;

                // vpux_loader.cpp:1163-1167: NO hasBufferInfoAtIndex check
                // here (unlike applyRelocations) — a missing entry errors out.
                let sym_value = self
                    .infer_buffer_container
                    .get_buffer_info_from_index(symbol_target_section_idx)?
                    .buffer
                    .as_ref()
                    .map(|b| b.get_buffer().vpu_addr())
                    .unwrap_or(0);
                if sym_value == 0 {
                    return Err(err(ErrorKind::Reloc, "Relocation target section has no valid address"));
                }
                target_symbol.st_value = target_symbol.st_value.wrapping_add(sym_value);

                reloc_func(relocation_target_addr, &target_symbol, addend)?;
            }

            target_section_buf.unlock(&*self.buffer_manager);
        }
        Ok(())
    }

    /// VPUXLoader::applyRelocations (vpux_loader.cpp:1178-1374).
    pub fn apply_relocations(
        &self,
        relocation_section_indexes: &[usize],
        on_scratch_update: bool,
    ) -> Result<(), LoaderError> {
        if on_scratch_update {
            return self.apply_scratch_relocations(); // vpux_loader.cpp:1179-1182
        }

        // Iterate over all relocation sections.
        for &relocation_section_idx in relocation_section_indexes {
            let relocations = self.reader.get_data::<Rela64>(relocation_section_idx)?;
            let reloc_sec_hdr = self.reader.get_shdr(relocation_section_idx)?;
            let num_relocs = self.reader.get_entries_num::<Rela64>(relocation_section_idx)?;

            // vpux_loader.cpp:1206-1208
            let sym_tab_idx = reloc_sec_hdr.sh_link;
            if !((sym_tab_idx as usize) < self.reader.get_sections_num() || (sym_tab_idx == VPU_RT_SYMTAB)) {
                return Err(err(ErrorKind::Range, "sh_link exceeds the number of entries."));
            }

            // vpux_loader.cpp:1210-1229 (RT branch does not set entries).
            let (sym_tabs, sym_tab_entries) = self.get_sym_tab(sym_tab_idx, false)?;
            if let SymTabs::Section(v) = &sym_tabs {
                if v.is_empty() && num_relocs > 0 {
                    return Err(err(ErrorKind::Runtime, "nullptr received for SymbolEntry pointer"));
                }
            }

            let reloc_sec_flags = reloc_sec_hdr.sh_flags;
            let target_section_idx: u32;
            if reloc_sec_flags & crate::elf::SHF_INFO_LINK != 0 {
                target_section_idx = reloc_sec_hdr.sh_info;
            } else {
                return Err(err(ErrorKind::Reloc, "Rela section with no target section"));
            }

            // vpux_loader.cpp:1241-1242
            if target_section_idx == 0 || target_section_idx as usize >= self.reader.get_sections_num() {
                return Err(err(ErrorKind::Reloc, "Invalid target section from rela section"));
            }

            let is_target_shared_scratch =
                self.shared_scratch_buffers.contains(&(target_section_idx as usize));

            // vpux_loader.cpp:1247-1249
            if !self.shared_scratch_buffers.is_empty() && is_target_shared_scratch {
                continue;
            }

            // vpux_loader.cpp:1258-1261
            let target_section_buf = self
                .infer_buffer_container
                .get_buffer_info_from_index(target_section_idx as usize)?
                .buffer
                .as_ref()
                .ok_or_else(|| err(ErrorKind::Range, "missing target section buffer"))?;
            target_section_buf.lock(&*self.buffer_manager);

            let target_section_addr = target_section_buf.get_buffer().cpu_addr();

            // Loop over all relocations in the current relocation section.
            for reloc_idx in 0..num_relocs {
                let relocation = relocations[reloc_idx];

                let rel_offset = relocation.r_offset;
                if rel_offset as usize >= target_section_buf.get_buffer().size() {
                    return Err(err(ErrorKind::Reloc, "RelocOffset outside of the section size"));
                }

                let rel_sym_idx = elf64_r_sym(relocation.r_info);

                let bounds_ok = if sym_tab_idx == VPU_RT_SYMTAB {
                    (rel_sym_idx as usize) < self.runtime_sym_tabs.len()
                } else {
                    (rel_sym_idx as usize) < sym_tab_entries
                };
                if !bounds_ok {
                    return Err(err(ErrorKind::Reloc, "SymTab index out of bounds!"));
                }

                let rel_type = elf64_r_type(relocation.r_info);
                let addend = relocation.r_addend;

                let reloc_func = relocation_func(rel_type)
                    .ok_or_else(|| err(ErrorKind::Reloc, "Invalid relocation type detected"))?;

                let reloc_size = relocation_size(rel_type).ok_or_else(|| {
                    err(ErrorKind::Reloc, "Relocation type not detected in standard relocation size map")
                })?;
                if rel_offset as usize + reloc_size as usize > target_section_buf.get_buffer().size() {
                    return Err(err(ErrorKind::Reloc, "Relocation writes overflow target section buffer"));
                }

                // The actual address that we need to modify.
                let relocation_target_addr = unsafe { target_section_addr.add(rel_offset as usize) };

                // Deliberate copy so we don't modify the contents of the
                // original elf.
                let mut target_symbol = match &sym_tabs {
                    SymTabs::Runtime => self.runtime_sym_tabs[rel_sym_idx as usize],
                    SymTabs::Section(v) => v[rel_sym_idx as usize],
                };
                // Index of the section targeted by this symbol.
                let symbol_target_section_idx = target_symbol.st_shndx as usize;

                // vpux_loader.cpp:1311-1321
                if !self.shared_scratch_buffers.is_empty() {
                    let is_symbol_shared_scratch =
                        self.shared_scratch_buffers.contains(&symbol_target_section_idx);
                    if is_symbol_shared_scratch {
                        // Scratch sharing is enabled but we are not triggered
                        // from updateScratchSharedBuffers, so the scratch
                        // address is not known yet: skip.
                        continue;
                    }
                }

                let mut sym_value: u64 = 0;
                // Check first if the symbol targets one of the inference
                // section buffers (vpux_loader.cpp:1324-1331).
                if self
                    .infer_buffer_container
                    .has_buffer_info_at_index(symbol_target_section_idx)
                {
                    sym_value = self
                        .infer_buffer_container
                        .get_buffer_info_from_index(symbol_target_section_idx)?
                        .buffer
                        .as_ref()
                        .map(|b| b.get_buffer().vpu_addr())
                        .unwrap_or(0);
                    if sym_value == 0 {
                        return Err(err(ErrorKind::Reloc, "Relocation target section has no valid address"));
                    }
                }

                // Dispatch between (1) regular relocation, (2) special
                // runtime symtab, (3) symtab override mode
                // (vpux_loader.cpp:1333-1366).
                if sym_value != 0 || sym_tab_idx == VPU_RT_SYMTAB {
                    // Regular relocation or special symtab.
                    target_symbol.st_value = target_symbol.st_value.wrapping_add(sym_value);
                } else {
                    // Symtab override mode.
                    if self.symbol_section_types.is_empty()
                        || self.runtime_sym_tabs.is_empty()
                        || self.symbol_section_types.len() != self.runtime_sym_tabs.len()
                    {
                        return Err(err(ErrorKind::Runtime, "Invalid runtime symbols configuration"));
                    }

                    let section_type =
                        self.reader.get_shdr(symbol_target_section_idx)?.sh_type;

                    let mut index = 0usize;
                    while index < self.symbol_section_types.len() {
                        if self.symbol_section_types[index] == section_type {
                            break;
                        }
                        index += 1;
                    }

                    if index >= self.symbol_section_types.len() {
                        return Err(err(
                            ErrorKind::Runtime,
                            "Could not find section buffer where the current symbol is located",
                        ));
                    }

                    target_symbol = self.runtime_sym_tabs[index];
                }

                reloc_func(relocation_target_addr, &target_symbol, addend)?;
            }

            target_section_buf.unlock(&*self.buffer_manager);
        }
        Ok(())
    }

    /// The templated VPUXLoader::applyRelocations (vpux_loader.cpp:1376-1435),
    /// used by applyJitRelocations. The C++ template parameters become the
    /// JitSymbol trait + resolve/relocate closures.
    fn apply_relocations_for<S, Resolve, Relocate>(
        &self,
        reloc_section_idx: usize,
        symbol_section_idx: usize,
        io_buffers: &[DeviceBuffer],
        target_section_ptr: *mut u8,
        target_section_size: usize,
        mut resolve_symbol: Resolve,
        mut relocate: Relocate,
    ) -> Result<(), LoaderError>
    where
        S: JitSymbol,
        Resolve: FnMut(&mut S, u32, &[DeviceBuffer]) -> Result<(), LoaderError>,
        Relocate: FnMut(u32, *mut u8, &S, i64) -> Result<(), LoaderError>,
    {
        let relocations = self.reader.get_data::<Rela64>(reloc_section_idx)?;
        let num_relocs = self.reader.get_entries_num::<Rela64>(reloc_section_idx)?;
        let symbols = S::parse_section(&self.reader, symbol_section_idx)?;
        let num_symbols = S::entries_num(&self.reader, symbol_section_idx)?;

        // Apply the actual relocations.
        for reloc_idx in 0..num_relocs {
            let relocation = relocations[reloc_idx];

            let rel_offset = relocation.r_offset;
            if rel_offset as usize >= target_section_size {
                return Err(err(ErrorKind::Reloc, "RelocOffset outside of the section size"));
            }

            let mut resolved_symbol: S;

            let sym_idx = elf64_r_sym(relocation.r_info);

            // ELF standard symbol index range starts from 1 (0 means
            // SHN_UNDEF). For DmaSymbol index 0 is allowed
            // (vpux_loader.cpp:1399-1403).
            let sym_idx_lower_limit = S::SYM_IDX_LOWER_LIMIT;
            if (sym_idx as u64) < sym_idx_lower_limit || sym_idx as usize >= num_symbols {
                return Err(err(ErrorKind::Reloc, "Symbol index out of bounds!"));
            }

            resolved_symbol = symbols[sym_idx as usize];
            resolve_symbol(&mut resolved_symbol, sym_idx, io_buffers)?;

            let rel_type = elf64_r_type(relocation.r_info);

            let reloc_size_info = relocation_size(rel_type);
            let dma_reloc_size_info = dma_relocation_size(rel_type);
            if reloc_size_info.is_none() && dma_reloc_size_info.is_none() {
                return Err(err(ErrorKind::Reloc, "Relocation type not detected in any relocation size maps"));
            }
            if reloc_size_info.is_some() && dma_reloc_size_info.is_some() {
                return Err(err(ErrorKind::Reloc, "Relocation type detected in both standard and DMA relocation size maps"));
            }
            let reloc_size = reloc_size_info.or(dma_reloc_size_info).unwrap();
            if rel_offset as usize + reloc_size as usize > target_section_size {
                return Err(err(ErrorKind::Reloc, "Relocation writes overflow target section buffer"));
            }

            let addend = relocation.r_addend;

            let target_addr = unsafe { target_section_ptr.add(rel_offset as usize) };

            relocate(rel_type, target_addr, &resolved_symbol, addend)?;
        }
        Ok(())
    }

    /// VPUXLoader::applyJitRelocations (vpux_loader.cpp:1437-1555).
    pub fn apply_jit_relocations(
        &self,
        inputs: &[DeviceBuffer],
        outputs: &[DeviceBuffer],
        profiling: &[DeviceBuffer],
    ) -> Result<(), LoaderError> {
        for &relocation_section_idx in &self.jit_relocations {
            let reloc_sec_hdr = self.reader.get_shdr(relocation_section_idx)?;

            // vpux_loader.cpp:1453-1455
            let sym_tab_idx = reloc_sec_hdr.sh_link;
            if !((sym_tab_idx as usize) < self.reader.get_sections_num()) {
                return Err(err(ErrorKind::Range, "sh_link exceeds the number of entries."));
            }

            // vpux_loader.cpp:1458
            if sym_tab_idx == VPU_RT_SYMTAB {
                return Err(err(ErrorKind::Reloc, "JitReloc pointing to runtime symtab idx"));
            }

            let sym_tab_section_hdr = self.reader.get_shdr(sym_tab_idx as usize)?;

            let reloc_sec_flags = reloc_sec_hdr.sh_flags;

            // getUserAddrs (vpux_loader.cpp:1464-1475).
            let user_addrs: &[DeviceBuffer] = if reloc_sec_flags & VPU_SHF_USERINPUT != 0 {
                inputs
            } else if reloc_sec_flags & VPU_SHF_USEROUTPUT != 0 {
                outputs
            } else if reloc_sec_flags & VPU_SHF_PROFOUTPUT != 0 {
                profiling
            } else {
                return Err(err(
                    ErrorKind::Reloc,
                    "Jit reloc section pointing neither to userInput nor userOutput",
                ));
            };

            let target_section_idx: u32;
            if reloc_sec_flags & crate::elf::SHF_INFO_LINK != 0 {
                target_section_idx = reloc_sec_hdr.sh_info;
            } else {
                return Err(err(ErrorKind::Reloc, "Rela section with no target section"));
            }

            // vpux_loader.cpp:1488-1492
            let target_section_buf = self
                .infer_buffer_container
                .get_buffer_info_from_index(target_section_idx as usize)?
                .buffer
                .as_ref()
                .ok_or_else(|| err(ErrorKind::Range, "missing target section buffer"))?;
            target_section_buf.lock(&*self.buffer_manager);

            let target_section_addr = target_section_buf.get_buffer().cpu_addr();
            let target_section_size = target_section_buf.get_buffer().size();

            if sym_tab_section_hdr.sh_type == crate::elf::SHT_SYMTAB {
                // resolveRuntimeSymbol (vpux_loader.cpp:1497-1504).
                let resolve_runtime_symbol =
                    |symbol: &mut Sym64, sym_idx: u32, io_buffers: &[DeviceBuffer]| -> Result<(), LoaderError> {
                        // Index 0 is reserved as STN_UNDEF; valid indices are
                        // 1-based since symIdx-1 indexes ioBuffers.
                        if sym_idx == 0 || sym_idx as usize > io_buffers.len() {
                            return Err(err(ErrorKind::Reloc, "Invalid symbol index for ioBuffers"));
                        }
                        symbol.st_value = io_buffers[sym_idx as usize - 1].vpu_addr();
                        Ok(())
                    };

                // applyRelocation (vpux_loader.cpp:1506-1514).
                let apply_relocation = |rel_type: u32,
                                        target_addr: *mut u8,
                                        resolved_symbol: &Sym64,
                                        addend: i64|
                 -> Result<(), LoaderError> {
                    let reloc_func = relocation_func(rel_type)
                        .ok_or_else(|| err(ErrorKind::Reloc, "Invalid relocation type detected"))?;
                    reloc_func(target_addr, resolved_symbol, addend)
                };

                let res = self.apply_relocations_for::<Sym64, _, _>(
                    relocation_section_idx,
                    sym_tab_idx as usize,
                    user_addrs,
                    target_section_addr,
                    target_section_size,
                    resolve_runtime_symbol,
                    apply_relocation,
                );
                target_section_buf.unlock(&*self.buffer_manager);
                res?;
            } else if sym_tab_section_hdr.sh_type == crate::elf::VPU_SHT_DMA_SYMBOLS {
                // resolveDmaSymbol (vpux_loader.cpp:1520-1536).
                let resolve_dma_symbol = |symbol: &mut DmaSymbolEntry,
                                          _sym_idx: u32,
                                          io_buffers: &[DeviceBuffer]|
                 -> Result<(), LoaderError> {
                    let buffer_idx = symbol.io_index as usize;
                    if buffer_idx >= io_buffers.len() {
                        return Err(err(ErrorKind::Reloc, "Invalid ioIndex for ioBuffers"));
                    }
                    symbol.address = io_buffers[buffer_idx].vpu_addr();
                    let io_buffer_user_strides = io_buffers[buffer_idx].get_user_stride();
                    if let Some(strides) = io_buffer_user_strides {
                        let user_strides_size = size_of::<DeviceBufferStrides>();
                        if user_strides_size > size_of::<[u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS]>() {
                            return Err(err(
                                ErrorKind::Reloc,
                                "Mismatch between symbol DMA strides and user strides",
                            ));
                        }
                        if user_strides_size > size_of::<[u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS]>() {
                            return Err(err(
                                ErrorKind::Reloc,
                                "Mismatch between symbol strides and user strides",
                            ));
                        }
                        symbol.dma_strides[..strides.len()].copy_from_slice(&strides);
                        symbol.strides[..strides.len()].copy_from_slice(&strides);
                    }
                    Ok(())
                };

                // applyDmaRelocation (vpux_loader.cpp:1538-1546).
                let apply_dma_relocation = |rel_type: u32,
                                            target_addr: *mut u8,
                                            resolved_symbol: &DmaSymbolEntry,
                                            addend: i64|
                 -> Result<(), LoaderError> {
                    let reloc_func = dma_relocation_func(rel_type)
                        .ok_or_else(|| err(ErrorKind::Reloc, "Invalid relocation type detected"))?;
                    reloc_func(target_addr, resolved_symbol, addend)
                };

                let res = self.apply_relocations_for::<DmaSymbolEntry, _, _>(
                    relocation_section_idx,
                    sym_tab_idx as usize,
                    user_addrs,
                    target_section_addr,
                    target_section_size,
                    resolve_dma_symbol,
                    apply_dma_relocation,
                );
                target_section_buf.unlock(&*self.buffer_manager);
                res?;
            } else {
                target_section_buf.unlock(&*self.buffer_manager);
                return Err(err(
                    ErrorKind::Reloc,
                    "Relocation section references unknown symtab section format",
                ));
            }
        }
        Ok(())
    }

    /// getAllocatedBuffers (vpux_loader.cpp:1557-1559).
    pub fn get_allocated_buffers(&self) -> Vec<DeviceBuffer> {
        self.infer_buffer_container.get_buffers_as_vector()
    }

    /// registerUserIO (vpux_loader.cpp:1561-1576).
    fn register_user_io(
        user_io: &mut Vec<DeviceBuffer>,
        symbols: &[Sym64],
        symbol_count: usize,
    ) {
        if symbol_count <= 1 {
            // Have a USER_IO symbols section with no symbols (warn only).
            return;
        }

        user_io.resize(symbol_count - 1, DeviceBuffer::default());

        // Symbol sections always start with an UNDEFINED symbol by standard.
        for symbol_ctr in 1..symbol_count {
            let sym = &symbols[symbol_ctr];
            user_io[symbol_ctr - 1] = DeviceBuffer::new(std::ptr::null_mut(), 0, sym.st_size as usize);
        }
    }

    /// earlyFetchIO (vpux_loader.cpp:1578-1605).
    fn early_fetch_io(&mut self, section_idx: usize) -> Result<(), LoaderError> {
        let section_flags = self.reader.get_shdr(section_idx)?.sh_flags;

        if section_flags & VPU_SHF_USERINPUT != 0 {
            if !self.user_inputs_descriptors.is_empty() {
                return Err(err(
                    ErrorKind::Sequence,
                    "User inputs already read.... potential more than one input section?",
                ));
            }
            let entries_num = self.reader.get_entries_num::<Sym64>(section_idx)?;
            let data = self.reader.get_data::<Sym64>(section_idx)?;
            Self::register_user_io(&mut self.user_inputs_descriptors, &data, entries_num);
        } else if section_flags & VPU_SHF_USEROUTPUT != 0 {
            if !self.user_outputs_descriptors.is_empty() {
                return Err(err(
                    ErrorKind::Sequence,
                    "User outputs already read.... potential more than one output section?",
                ));
            }
            let entries_num = self.reader.get_entries_num::<Sym64>(section_idx)?;
            let data = self.reader.get_data::<Sym64>(section_idx)?;
            Self::register_user_io(&mut self.user_outputs_descriptors, &data, entries_num);
        } else if section_flags & VPU_SHF_PROFOUTPUT != 0 {
            if !self.prof_outputs_descriptors.is_empty() {
                return Err(err(
                    ErrorKind::Sequence,
                    "Profiling outputs already read.... potential more than one output section?",
                ));
            }
            let entries_num = self.reader.get_entries_num::<Sym64>(section_idx)?;
            let data = self.reader.get_data::<Sym64>(section_idx)?;
            Self::register_user_io(&mut self.prof_outputs_descriptors, &data, entries_num);
        }
        Ok(())
    }

    /// getInputBuffers (vpux_loader.cpp:1607-1609).
    pub fn get_input_buffers(&self) -> Vec<DeviceBuffer> {
        self.user_inputs_descriptors.clone()
    }

    /// getOutputBuffers (vpux_loader.cpp:1611-1613).
    pub fn get_output_buffers(&self) -> Vec<DeviceBuffer> {
        self.user_outputs_descriptors.clone()
    }

    /// getProfBuffers (vpux_loader.cpp:1615-1617).
    pub fn get_prof_buffers(&self) -> Vec<DeviceBuffer> {
        self.prof_outputs_descriptors.clone()
    }

    /// checkSectionType (vpux_loader.cpp:1619-1621).
    fn check_section_type(section: &Shdr64, sec_type: u32) -> bool {
        section.sh_type == sec_type
    }

    /// getSectionsOfType (vpux_loader.cpp:1623-1637).
    pub fn get_sections_of_type(&self, sec_type: u32) -> Result<Vec<ManagedBuffer>, LoaderError> {
        if !has_memory_footprint(sec_type) {
            return Err(err(ErrorKind::Runtime, "Can't access data of NOBITS-like section"));
        }

        let mut ret_vector = Vec::new();

        if let Some(section_indexes) = self.section_map.get(&sec_type) {
            for &section_index in section_indexes {
                if let Some(section_buffer) =
                    self.reader.get_data_buffer(&*self.buffer_manager, section_index, false)?
                {
                    ret_vector.push(section_buffer);
                }
            }
        }

        Ok(ret_vector)
    }

    /// setInferencesMayBeRunInParallel (vpux_loader.cpp:1639-1641).
    pub fn set_inferences_may_be_run_in_parallel(&mut self, v: bool) {
        self.inferences_may_be_run_in_parallel = v;
    }

    /// getInferencesMayBeRunInParallel (vpux_loader.cpp:1643-1645).
    pub fn get_inferences_may_be_run_in_parallel(&self) -> bool {
        self.inferences_may_be_run_in_parallel
    }

    /// Section lookup by name over the Reader's translated surface
    /// (reader.hpp:53-55 Section::getName + :60-66 getData) — the C++
    /// VPUXLoader hands out Section objects; the index-based Rust Reader
    /// exposes the same data through this helper.
    pub fn get_section_data_by_name(&self, name: &str) -> Option<Vec<u8>> {
        for idx in 0..self.reader.get_sections_num() {
            if self.reader.section_name(idx).ok()? == name {
                return self.reader.get_data::<u8>(idx).ok();
            }
        }
        None
    }

    /// The ALLOCATED device buffer of a named section (Section::getName +
    /// the infer buffer container): reads through this return the live,
    /// relocated bytes — the counterpart of the C++ handing out the loaded
    /// Section's ManagedBuffer.
    pub fn get_section_buffer_by_name(&self, name: &str) -> Option<DeviceBuffer> {
        for idx in 0..self.reader.get_sections_num() {
            if self.reader.section_name(idx).ok()? == name {
                return self
                    .infer_buffer_container
                    .get_buffer_info_from_index(idx)
                    .ok()?
                    .buffer
                    .as_ref()
                    .map(|b| b.get_buffer());
            }
        }
        None
    }

    /// updateSharedScratchBuffers (vpux_loader.cpp:1647-1669).
    pub fn update_shared_scratch_buffers(
        &mut self,
        new_buffers: &[DeviceBuffer],
    ) -> Result<(), LoaderError> {
        if self.shared_scratch_buffers.len() != new_buffers.len() {
            return Err(err(
                ErrorKind::Runtime,
                "Incorrect amount of buffers for updateSharedScratchBuffers",
            ));
        }
        if self.shared_scratch_buffers.is_empty() {
            return Ok(());
        }

        let mut changed = false;
        for (i, new_buffer) in new_buffers.iter().enumerate() {
            let idx = self.shared_scratch_buffers[i];
            let old_vpu = self
                .infer_buffer_container
                .get_buffer_info_from_index(idx)?
                .buffer
                .as_ref()
                .map(|b| b.get_buffer().vpu_addr())
                .unwrap_or(0);
            if new_buffer.vpu_addr() != old_vpu {
                changed = true;
                let info = self.infer_buffer_container.get_buffer_info_from_index_mut(idx)?;
                if let Some(b) = info.buffer.as_mut() {
                    b.reset_buffer(*new_buffer);
                }
            }
        }

        if changed {
            // Don't reload buffers; rely on scratch relocations being "pure"
            // (vpux_loader.cpp:1666-1668).
            let indexes = self.relocation_section_indexes.clone();
            self.apply_relocations(&indexes, true)?;
        }
        Ok(())
    }
}

/// The SymbolType template parameter of the JIT applyRelocations overload
/// (vpux_loader.cpp:1376-1435): elf::SymbolEntry or elf::DmaSymbolEntry.
trait JitSymbol: Sized + Copy {
    /// 1 for SymbolEntry (SHN_UNDEF at 0), 0 for DmaSymbolEntry
    /// (vpux_loader.cpp:1399-1406).
    const SYM_IDX_LOWER_LIMIT: u64;
    fn parse_section(reader: &Reader, idx: usize) -> Result<Vec<Self>, LoaderError>;
    fn entries_num(reader: &Reader, idx: usize) -> Result<usize, LoaderError>;
}

impl JitSymbol for Sym64 {
    const SYM_IDX_LOWER_LIMIT: u64 = 1;
    fn parse_section(reader: &Reader, idx: usize) -> Result<Vec<Sym64>, LoaderError> {
        reader.get_data::<Sym64>(idx)
    }
    fn entries_num(reader: &Reader, idx: usize) -> Result<usize, LoaderError> {
        reader.get_entries_num::<Sym64>(idx)
    }
}

impl JitSymbol for DmaSymbolEntry {
    const SYM_IDX_LOWER_LIMIT: u64 = 0;
    fn parse_section(reader: &Reader, idx: usize) -> Result<Vec<DmaSymbolEntry>, LoaderError> {
        reader.get_data::<DmaSymbolEntry>(idx)
    }
    fn entries_num(reader: &Reader, idx: usize) -> Result<usize, LoaderError> {
        reader.get_entries_num::<DmaSymbolEntry>(idx)
    }
}

/// AllocatedDeviceBuffer destruction (managed_buffer.cpp:63-66) — Rust has no
/// destructor back-reference to the BufferManager, so the loader's Drop
/// performs the deallocations the C++ destructors would have done.
impl Drop for VpuxLoader {
    fn drop(&mut self) {
        for (_, info) in self.infer_buffer_container.iter_mut() {
            if let Some(b) = info.buffer.as_mut() {
                b.deallocate(&*self.buffer_manager);
            }
        }
        for (_, info) in self.backup_buffer_container.iter_mut() {
            if let Some(b) = info.buffer.as_mut() {
                b.deallocate(&*self.buffer_manager);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::{
        build_elf, Rela64, SectionSpec, Sym64, SHT_PROGBITS, SHT_RELA, SHT_SYMTAB,
        VPU_SHF_USERINPUT, VPU_STT_ENTRY,
    };
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::mem::{offset_of, size_of};

    // --- C++ static_assert pins -------------------------------------------------

    /// dma_symbol_entry.hpp:33-42.
    #[test]
    fn dma_symbol_entry_layout() {
        assert_eq!(size_of::<DmaSymbolEntry>(), 144, "DmaSymbolEntry size is not 144 bytes");
        assert_eq!(align_of::<DmaSymbolEntry>(), 8, "DmaSymbolEntry alignment is not 8 bytes");
        assert_eq!(offset_of!(DmaSymbolEntry, io_index) % 4, 0);
        assert_eq!(offset_of!(DmaSymbolEntry, address) % 8, 0);
        assert_eq!(offset_of!(DmaSymbolEntry, shapes) % 4, 0);
        assert_eq!(offset_of!(DmaSymbolEntry, strides) % 4, 0);
        assert_eq!(offset_of!(DmaSymbolEntry, tile_offsets) % 4, 0);
        assert_eq!(offset_of!(DmaSymbolEntry, dma_shapes) % 4, 0);
        assert_eq!(offset_of!(DmaSymbolEntry, dma_strides) % 4, 0);
        assert_eq!(offset_of!(DmaSymbolEntry, dma_size) % 4, 0);
    }

    /// vpu_dma_hw_40xx.h:414 + the field offsets the DMA relocations write.
    #[test]
    fn dma_descriptor_layout() {
        assert_eq!(size_of::<DmaDescriptor>(), 192, "DmaDescriptor size != 192");
        assert_eq!(offset_of!(DmaDescriptor, cfg), 16);
        assert_eq!(offset_of!(DmaDescriptor, width), 24);
        assert_eq!(offset_of!(DmaDescriptor, src_offsetof), 40);
        assert_eq!(offset_of!(DmaDescriptor, dst_offsetof), 48);
        assert_eq!(offset_of!(DmaDescriptor, barrier), 64);
        assert_eq!(offset_of!(DmaDescriptor, dim_size_1), 96);
        assert_eq!(offset_of!(DmaDescriptor, stride_src_1), 104);
        assert_eq!(offset_of!(DmaDescriptor, dim_size_2), 112);
        assert_eq!(offset_of!(DmaDescriptor, stride_src_2), 120);
        assert_eq!(offset_of!(DmaDescriptor, dim_size_src_3), 128);
        assert_eq!(offset_of!(DmaDescriptor, dim_size_dst_5), 140);
        assert_eq!(offset_of!(DmaDescriptor, stride_src_3), 144);
        assert_eq!(offset_of!(DmaDescriptor, stride_dst_5), 164);
        assert_eq!(offset_of!(DmaDescriptor, task_dyn_addr), 172);
        assert_eq!(offset_of!(DmaDescriptor, pad), 184);
    }

    // --- unit tests of the translated arithmetic ---------------------------------

    #[test]
    fn to_dpu_multicast_base_masks() {
        // vpux_loader.cpp:43-70: broadcast bits [22:21] select the multicast
        // mask; base pointer keeps everything outside 0x00C0'0000.
        assert_eq!(to_dpu_multicast_base(0x1234_5678 & !0x00C0_0000).unwrap(), 0x1234_5678 & !0x00C0_0000);
        let broadcast = (0x1234_5678 & !0x00C0_0000) | (2u32 << 20);
        // broadcast_mask 2 -> multicast_mask 0x0002 -> base_mask (2 & 0xf) << 20
        assert_eq!(to_dpu_multicast_base(broadcast).unwrap(), (0x1234_5678 & !0x00C0_0000) | (2 << 20));
    }

    #[test]
    fn vpu_64_bit_relocation_writes_sum() {
        let mut buf = [0u8; 16];
        let sym = Sym64 {
            st_value: 0x1000,
            ..Default::default()
        };
        vpu_64_bit_relocation(buf.as_mut_ptr(), &sym, 0x40).unwrap();
        assert_eq!(u64::from_le_bytes(buf[0..8].try_into().unwrap()), 0x1040);
    }

    #[test]
    fn vpu_lo_21_bit_relocation_masks() {
        let mut buf = [0xFF00_0000u32.to_le_bytes(); 1].concat();
        let sym = Sym64 {
            st_value: 0x1234_56FF,
            ..Default::default()
        };
        vpu_lo_21_bit_relocation(buf.as_mut_ptr(), &sym, 1).unwrap();
        let v = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        assert_eq!(v, 0xFF00_0000 | (0x1234_5700 & LO_21_BIT_MASK));
    }

    #[test]
    fn vpu_16_bit_lsb_21_rshift_5_lshift_custom() {
        // vpux_loader.cpp:342-370: [17:31] = src>>1<<16, [14] = src&1; the
        // bits outside the mask survive the &=.
        let mut buf = vec![0xFFu8; 4];
        let sym = Sym64 {
            st_value: 0x3F << 5, // src_value = 0x3F after >> 5
            ..Default::default()
        };
        vpu_16_bit_lsb_21_rshift_5_lshift_custom_relocation(buf.as_mut_ptr(), &sym, 0).unwrap();
        let v = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        let src = 0x3Fu32;
        let converted = ((src & !1) << 16) | ((src & 1) << 14);
        let kept = 0xFFFF_FFFFu32 & !0xFFFE_4000u32;
        assert_eq!(v, kept | converted);
    }

    #[test]
    fn reduce_dma_dims_fully_contiguous() {
        // relocations.cpp:18-57: all-compact case collapses to one dim.
        let shapes = [2, 3, 1, 1, 1, 1];
        let strides = [1, 2, 6, 0, 0, 0]; // * dmaSize(1) keeps it compact
        let mut rs = [1u32; 6];
        let mut rstr = [0u32; 6];
        reduce_dma_dims(&shapes, &strides, 1, &mut rs, &mut rstr);
        assert_eq!(rs[0], 6);
        assert_eq!(rstr[0], 1);
    }

    #[test]
    fn dma_task_input_relocation_writes_descriptor() {
        let mut desc = DmaDescriptor::default();
        let mut sym = DmaSymbolEntry::default();
        sym.address = 0x2000;
        sym.dma_shapes = [16, 2, 1, 1, 1, 1];
        sym.dma_strides = [1, 32, 0, 0, 0, 0]; // dim 1 non-compact
        sym.dma_size = 1;
        dma_task_input_relocation(
            &mut desc as *mut DmaDescriptor as *mut u8,
            &sym,
            0,
        )
        .unwrap();
        // reduceDmaDims: contiguous 16 collapses into width, dim 1 keeps
        // shape 2 / stride 32 (relocations.cpp:40-49).
        assert_eq!(desc.width.src, 16);
        assert_eq!(desc.dim_size_1.src, 1); // shape 2 -> 2-1
        assert_eq!(desc.stride_src_1, 32);
        assert_eq!(desc.src_offsetof, 0x2000);
    }

    // --- end-to-end load with a fake BufferManager -------------------------------

    /// A host-side BufferManager: carves 64-aligned buffers out of an arena
    /// and hands out monotonically increasing fake VPU addresses. Send + Sync
    /// (Mutex/atomics) because the BufferManager trait is shared behind Arc.
    struct FakeBufferManager {
        arena: Mutex<Vec<u8>>,
        cursor: AtomicUsize,
        next_vpu: AtomicU64,
    }

    impl FakeBufferManager {
        fn new() -> FakeBufferManager {
            FakeBufferManager {
                arena: Mutex::new(vec![0u8; 1 << 20]),
                cursor: AtomicUsize::new(0),
                next_vpu: AtomicU64::new(0x1_0000_0000),
            }
        }
    }

    impl BufferManager for FakeBufferManager {
        fn allocate(&self, specs: &BufferSpecs) -> Result<DeviceBuffer, LoaderError> {
            let mut cursor = self.cursor.load(Ordering::Relaxed);
            cursor = (cursor + 63) & !63;
            let size = specs.size as usize;
            let base = cursor;
            cursor += size.max(64);
            self.cursor.store(cursor, Ordering::Relaxed);
            let cpu = {
                let arena = self.arena.lock().unwrap();
                unsafe { arena.as_ptr().add(base) as *mut u8 }
            };
            let vpu = self.next_vpu.fetch_add(0x10_0000, Ordering::Relaxed);
            Ok(DeviceBuffer::new(cpu, vpu, size))
        }
        fn deallocate(&self, _dev: &mut DeviceBuffer) {}
        fn lock(&self, _dev: &DeviceBuffer) {}
        fn unlock(&self, _dev: &DeviceBuffer) {}
        fn copy(&self, to: &mut DeviceBuffer, from: &[u8]) -> Result<usize, LoaderError> {
            unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.cpu_addr(), from.len()) };
            Ok(from.len())
        }
    }

    fn sym(info: u8, shndx: u16, value: u64, size: u64) -> Sym64 {
        Sym64 {
            st_name: 0,
            st_info: info,
            st_other: 0,
            st_shndx: shndx,
            st_value: value,
            st_size: size,
        }
    }

    #[test]
    fn load_relocates_and_finds_entry() {
        // text section (index 1), symtab (index 2), rela (index 3).
        let mut text = SectionSpec::new("text", SHT_PROGBITS, crate::elf::SHF_ALLOC | crate::elf::SHF_WRITE, 64, vec![0u8; 64]);
        text.sh_entsize = 0;

        let mut symtab_spec = SectionSpec::new(
            "symtab",
            SHT_SYMTAB,
            0,
            1,
            vec![],
        );
        symtab_spec.sh_entsize = size_of::<Sym64>() as u64;
        let syms: Vec<u8> = vec![
            Sym64::default(),                                  // index 0: UNDEF
            sym(VPU_STT_ENTRY, 1, 0, 64),                      // index 1: entry -> text
        ]
        .iter()
        .flat_map(|s| {
            (0..size_of::<Sym64>())
                .map(|i| unsafe { *(s as *const Sym64 as *const u8).add(i) })
                .collect::<Vec<u8>>()
        })
        .collect();
        symtab_spec.data = syms;
        symtab_spec.link = None;
        symtab_spec.info = None;

        let mut rela_spec = SectionSpec::new(
            "rela",
            SHT_RELA,
            crate::elf::SHF_INFO_LINK,
            1,
            vec![],
        );
        rela_spec.sh_entsize = size_of::<Rela64>() as u64;
        let rela = Rela64::new(0, 1, crate::elf::R_VPU_64, 0x100);
        rela_spec.data = unsafe {
            (0..size_of::<Rela64>())
                .map(|i| *(&rela as *const Rela64 as *const u8).add(i))
                .collect()
        };
        rela_spec.link = Some("symtab");
        rela_spec.info = Some("text");

        let blob = build_elf(vec![text, symtab_spec, rela_spec]);

        let bm = FakeBufferManager::new();
        let mut loader = VpuxLoader::from_blob(blob, Arc::new(bm)).unwrap();
        loader.load(&[], false, &[], false).unwrap();

        // getEntry: entry symbol shndx -> text buffer.
        let entry = loader.get_entry().unwrap();
        assert_ne!(entry.vpu_addr(), 0);
        assert_eq!(entry.size(), 64);

        // applyRelocations wrote S + A at text[0..8], where S is the
        // allocated text buffer's vpu_addr.
        let patched = unsafe { (entry.cpu_addr() as *const u64).read_unaligned() };
        assert_eq!(patched, entry.vpu_addr().wrapping_add(0x100));

        // Double load must fail (vpux_loader.cpp:689).
        let again = loader.load(&[], false, &[], false);
        assert_eq!(again.unwrap_err().kind, ErrorKind::Sequence);
    }

    #[test]
    fn jit_relocations_patch_user_io() {
        // text (1), userinput symtab (2), JIT rela (3).
        let text = SectionSpec::new(
            "text",
            SHT_PROGBITS,
            crate::elf::SHF_ALLOC | crate::elf::SHF_WRITE,
            64,
            vec![0u8; 64],
        );

        let mut symtab_spec = SectionSpec::new("iosym", SHT_SYMTAB, VPU_SHF_USERINPUT, 1, vec![]);
        symtab_spec.sh_entsize = size_of::<Sym64>() as u64;
        let syms: Vec<u8> = vec![
            Sym64::default(),                     // index 0: UNDEF
            sym(VPU_STT_ENTRY, 1, 0, 128),        // index 1: entry + input 0
        ]
        .iter()
        .flat_map(|s| {
            (0..size_of::<Sym64>())
                .map(|i| unsafe { *(s as *const Sym64 as *const u8).add(i) })
                .collect::<Vec<u8>>()
        })
        .collect();
        symtab_spec.data = syms;

        let mut rela_spec = SectionSpec::new(
            "jitrela",
            SHT_RELA,
            VPU_SHF_JIT | VPU_SHF_USERINPUT | crate::elf::SHF_INFO_LINK,
            1,
            vec![],
        );
        rela_spec.sh_entsize = size_of::<Rela64>() as u64;
        let rela = Rela64::new(8, 1, crate::elf::R_VPU_64, 0);
        rela_spec.data = unsafe {
            (0..size_of::<Rela64>())
                .map(|i| *(&rela as *const Rela64 as *const u8).add(i))
                .collect()
        };
        rela_spec.link = Some("iosym");
        rela_spec.info = Some("text");

        let blob = build_elf(vec![text, symtab_spec, rela_spec]);

        let bm = FakeBufferManager::new();
        let mut loader = VpuxLoader::from_blob(blob, Arc::new(bm)).unwrap();
        loader.load(&[], false, &[], false).unwrap();

        // earlyFetchIO registered one input descriptor of size 128
        // (vpux_loader.cpp:1578-1605).
        let inputs = loader.get_input_buffers();
        assert_eq!(inputs.len(), 1);
        assert_eq!(inputs[0].size(), 128);
        assert_eq!(inputs[0].vpu_addr(), 0);

        let user_input = DeviceBuffer::new(std::ptr::null_mut(), 0x5000_0000, 128);
        loader
            .apply_jit_relocations(&[user_input], &[], &[])
            .unwrap();

        let entry = loader.get_entry().unwrap();
        let patched = unsafe {
            (entry.cpu_addr().add(8) as *const u64).read_unaligned()
        };
        assert_eq!(patched, 0x5000_0000);
    }

    #[test]
    fn unrecognized_section_outside_user_range_throws() {
        // SHT_DYNSYM maps to Action::Error (vpux_loader.cpp:439); the ctor
        // tolerates it, load() throws "Unexpected section type"
        // (vpux_loader.cpp:838-841).
        let bad = SectionSpec::new("bad", SHT_DYNSYM, 0, 1, vec![0u8; 8]);
        let blob = build_elf(vec![bad]);
        let bm = FakeBufferManager::new();
        let mut loader = VpuxLoader::from_blob(blob, Arc::new(bm)).unwrap();
        let e = loader.load(&[], false, &[], false).err().unwrap();
        assert_eq!(e.kind, ErrorKind::Section);
        assert!(e.message.contains("Unexpected section type"));
    }

    #[test]
    fn load_rejects_rela_without_info_link() {
        let text = SectionSpec::new("t", SHT_PROGBITS, crate::elf::SHF_ALLOC | crate::elf::SHF_WRITE, 64, vec![0u8; 64]);
        let mut symtab_spec = SectionSpec::new("symtab", SHT_SYMTAB, 0, 1, vec![]);
        symtab_spec.sh_entsize = size_of::<Sym64>() as u64;
        symtab_spec.data = vec![0u8; size_of::<Sym64>()];
        let mut rela_spec = SectionSpec::new("rela", SHT_RELA, 0, 1, vec![]);
        rela_spec.sh_entsize = size_of::<Rela64>() as u64;
        rela_spec.data = vec![0u8; size_of::<Rela64>()];
        rela_spec.link = Some("symtab");
        // no SHF_INFO_LINK -> "Rela section with no target section"
        let blob = build_elf(vec![text, symtab_spec, rela_spec]);
        let bm = FakeBufferManager::new();
        let mut loader = VpuxLoader::from_blob(blob, Arc::new(bm)).unwrap();
        let e = loader.load(&[], false, &[], false).err().unwrap();
        assert_eq!(e.kind, ErrorKind::Reloc);
        assert!(e.message.contains("no target section"));
    }
}
