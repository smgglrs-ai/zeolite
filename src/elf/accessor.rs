//! vpux_elf core accessor, 1:1 from npu_compiler_elf/core/include/vpux_elf/
//! accessor.hpp + src/accessor.cpp. The AccessManager trait and
//! DdrAccessManager (= DDRAccessManager<DDRStandardEmplace,
//! HybridBufferFactory>, the loader's configuration) were translated during
//! Stage 4 inside vpux_loader.rs; per translation-plan rule 1 they MOVE here
//! (vpux_loader re-exports them) instead of being duplicated. The variants
//! the loader never used — DDRNeverEmplace/DDRAlwaysEmplace,
//! DDRAccessManager<DDRAlwaysEmplace>, FSAccessManager — are translated
//! here for the first time.
//!
//! The C++ BufferManager/ManagedBuffer/BufferSpecs machinery lives in the
//! loader component (loader/include/vpux_headers/) and stays in
//! vpux_loader.rs; the `bm` parameter of `read_internal` is the Rust
//! rendering of the C++ BufferFactory holding a BufferManager*
//! (accessor.hpp:94-131).

use crate::elf::types::*;
use crate::elf::utils::{has_npu_access, is_power_of_two};
use crate::vpux_loader::{
    err, BufferManager, BufferSpecs, DeviceBuffer, ErrorKind, LoaderError, ManagedBuffer,
};

// --- accessor.hpp:27-43 -----------------------------------------------------------

/// AccessManager (accessor.hpp:27-43). `read` covers readExternal's bulk
/// data fetch; `read_internal` is readInternal. Send + Sync: the driver's
/// DriverAccessManager is shared between the ElfParser and every loader
/// Reader (a raw pointer in C++, an Arc/Box here).
pub trait AccessManager: Send + Sync {
    /// AccessManager::getSize (accessor.cpp:13-15).
    fn size(&self) -> usize;
    /// readExternal (accessor.hpp:139-146) — bulk read into a caller buffer.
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

// --- accessor.hpp:51-81 (emplace policies) -----------------------------------------

/// DDRStandardEmplace (accessor.hpp:51-65): full NPU access compatible when
/// run by the NPU itself; the emplaced address must satisfy the alignment.
pub struct DdrStandardEmplace;

impl DdrStandardEmplace {
    /// accessor.hpp:53-64.
    pub fn can_emplace(addr: usize, specs: &BufferSpecs) -> bool {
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

/// DDRNeverEmplace (accessor.hpp:68-73): full NPU access compatible when
/// coupled with an NPU-compatible buffer factory — never emplaces.
pub struct DdrNeverEmplace;

impl DdrNeverEmplace {
    /// accessor.hpp:70-72.
    pub fn can_emplace(_addr: usize, _specs: &BufferSpecs) -> bool {
        false
    }
}

/// DDRAlwaysEmplace (accessor.hpp:76-81): not NPU access compatible — to be
/// used only for CPU simulations.
pub struct DdrAlwaysEmplace;

impl DdrAlwaysEmplace {
    /// accessor.hpp:78-80.
    pub fn can_emplace(_addr: usize, _specs: &BufferSpecs) -> bool {
        true
    }
}

// --- accessor.hpp:83-131 (buffer factories) -----------------------------------------

/// BufferFactoryBase (accessor.hpp:83-92).
pub fn get_emplaced_buffer(
    addr: *mut u8,
    specs: BufferSpecs,
) -> Result<ManagedBuffer, LoaderError> {
    if addr.is_null() {
        return Err(err(ErrorKind::Runtime, "nullptr buffer"));
    }
    Ok(ManagedBuffer::static_new(addr, specs))
}

/// HybridBufferFactory::getAllocatedBuffer (accessor.hpp:115-131):
/// AllocatedDeviceBuffer for NPU-access sections, DynamicBuffer otherwise.
pub fn hybrid_get_allocated_buffer(
    bm: &dyn BufferManager,
    specs: BufferSpecs,
) -> Result<ManagedBuffer, LoaderError> {
    if has_npu_access(specs.proc_flags) {
        ManagedBuffer::allocated_new(bm, specs)
    } else {
        ManagedBuffer::dynamic_new(specs)
    }
}

/// DynamicBufferFactory::getAllocatedBuffer (accessor.hpp:108-113).
pub fn dynamic_get_allocated_buffer(specs: BufferSpecs) -> Result<ManagedBuffer, LoaderError> {
    ManagedBuffer::dynamic_new(specs)
}

// --- accessor.hpp:133-183 (DDRAccessManager) ----------------------------------------

/// DDRAccessManager<DDRStandardEmplace, HybridBufferFactory>
/// (accessor.hpp:133-183): owns the blob, emplaces a StaticBuffer when the
/// in-blob address satisfies the alignment, otherwise builds an Allocated
/// (NPU-access) or Dynamic (host) buffer and copies the data in.
pub struct DdrAccessManager {
    blob: Box<[u8]>, // boxed so emplaced pointers stay valid
}

impl DdrAccessManager {
    pub fn new(blob: Vec<u8>) -> DdrAccessManager {
        DdrAccessManager {
            blob: blob.into_boxed_slice(),
        }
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

        if DdrStandardEmplace::can_emplace(target_addr as usize, specs) {
            // BufferFactoryBase::getEmplacedBuffer (accessor.hpp:85-91).
            return Ok(ManagedBuffer::static_new(target_addr, *specs));
        }

        // HybridBufferFactory::getAllocatedBuffer (accessor.hpp:120-127).
        let buffer = hybrid_get_allocated_buffer(bm, *specs)?;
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

// --- accessor.hpp:189-199 (DDRAccessManager<DDRAlwaysEmplace>) ----------------------

/// The specialization that only produces static (emplaced) buffers; usable
/// only for CPU-side consumers.
pub struct DdrAlwaysEmplaceAccessManager {
    blob: Box<[u8]>,
}

impl DdrAlwaysEmplaceAccessManager {
    pub fn new(blob: Vec<u8>) -> Self {
        DdrAlwaysEmplaceAccessManager {
            blob: blob.into_boxed_slice(),
        }
    }
}

impl AccessManager for DdrAlwaysEmplaceAccessManager {
    fn size(&self) -> usize {
        self.blob.len()
    }

    fn read(&self, offset: usize, buf: &mut [u8]) -> Result<(), LoaderError> {
        if offset > self.blob.len() || buf.len() > self.blob.len() - offset {
            return Err(err(ErrorKind::Access, "Read request out of bounds"));
        }
        buf.copy_from_slice(&self.blob[offset..offset + buf.len()]);
        Ok(())
    }

    fn read_internal(
        &self,
        _bm: &dyn BufferManager,
        offset: usize,
        specs: &BufferSpecs,
    ) -> Result<ManagedBuffer, LoaderError> {
        // accessor.hpp:195.
        if offset > self.blob.len() || (specs.size as usize) > self.blob.len() - offset {
            return Err(err(ErrorKind::Access, "Read request out of bounds"));
        }
        let target = unsafe { self.blob.as_ptr().add(offset) as *mut u8 };
        // BufferFactoryBase::getEmplacedBufferStatic (accessor.hpp:85-88).
        get_emplaced_buffer(target, *specs)
    }
}

// --- accessor.hpp:201-240 (FSAccessManager) -----------------------------------------

/// FSAccessManager<DynamicBufferFactory> (accessor.hpp:201-240): reads the
/// ELF from a file, always allocating DynamicBuffers.
pub struct FsAccessManager {
    file: std::sync::Mutex<std::fs::File>,
    size: usize,
}

impl FsAccessManager {
    /// accessor.hpp:204-211.
    pub fn new(elf_file_name: &str) -> Result<FsAccessManager, LoaderError> {
        let file = std::fs::File::open(elf_file_name).map_err(|_| {
            err(
                ErrorKind::Access,
                format!("unable to access binary file {}", elf_file_name),
            )
        })?;
        let size = file
            .metadata()
            .map_err(|_| err(ErrorKind::Access, "unable to stat binary file"))?
            .len() as usize;
        Ok(FsAccessManager {
            file: std::sync::Mutex::new(file),
            size,
        })
    }
}

impl AccessManager for FsAccessManager {
    fn size(&self) -> usize {
        self.size
    }

    /// accessor.hpp:220-228.
    fn read_internal(
        &self,
        _bm: &dyn BufferManager,
        offset: usize,
        specs: &BufferSpecs,
    ) -> Result<ManagedBuffer, LoaderError> {
        if offset > self.size || (specs.size as usize) > self.size - offset {
            return Err(err(ErrorKind::Access, "Read request out of bounds"));
        }
        let buffer = dynamic_get_allocated_buffer(*specs)?;
        use std::os::unix::fs::FileExt;
        let mut file = self.file.lock().unwrap();
        // the C++ seekg(offset)+read pair, done through positional reads
        let mut done = 0usize;
        let total = specs.size as usize;
        while done < total {
            let n = file
                .read_at(
                    unsafe {
                        std::slice::from_raw_parts_mut(
                            buffer.get_buffer().cpu_addr().add(done),
                            total - done,
                        )
                    },
                    (offset + done) as u64,
                )
                .map_err(|_| err(ErrorKind::Access, "file read failed"))?;
            if n == 0 {
                return Err(err(ErrorKind::Access, "file read hit EOF"));
            }
            done += n;
        }
        Ok(buffer)
    }

    /// accessor.hpp:229-235.
    fn read(&self, offset: usize, buf: &mut [u8]) -> Result<(), LoaderError> {
        if offset > self.size || buf.len() > self.size - offset {
            return Err(err(ErrorKind::Access, "Read request out of bounds"));
        }
        use std::os::unix::fs::FileExt;
        let file = self.file.lock().unwrap();
        file.read_exact_at(buf, offset as u64)
            .map_err(|_| err(ErrorKind::Access, "file read failed"))?;
        Ok(())
    }
}

// --- DDRNeverEmplace + DynamicBufferFactory configuration ---------------------------

/// DDRAccessManager<DDRNeverEmplace, DynamicBufferFactory>
/// (accessor.hpp:152-183 with the never-emplace policy): always returns
/// owned DynamicBuffers with the bytes copied in. Used by the ElfFile
/// convenience parser (elf/reader.rs).
pub struct DdrNeverEmplaceAccessManager {
    blob: Box<[u8]>,
}

impl DdrNeverEmplaceAccessManager {
    pub fn new(blob: Vec<u8>) -> Self {
        DdrNeverEmplaceAccessManager {
            blob: blob.into_boxed_slice(),
        }
    }
}

impl AccessManager for DdrNeverEmplaceAccessManager {
    fn size(&self) -> usize {
        self.blob.len()
    }

    fn read(&self, offset: usize, buf: &mut [u8]) -> Result<(), LoaderError> {
        if offset > self.blob.len() || buf.len() > self.blob.len() - offset {
            return Err(err(ErrorKind::Access, "Read request out of bounds"));
        }
        buf.copy_from_slice(&self.blob[offset..offset + buf.len()]);
        Ok(())
    }

    fn read_internal(
        &self,
        _bm: &dyn BufferManager,
        offset: usize,
        specs: &BufferSpecs,
    ) -> Result<ManagedBuffer, LoaderError> {
        if offset > self.blob.len() || (specs.size as usize) > self.blob.len() - offset {
            return Err(err(ErrorKind::Access, "Read request out of bounds"));
        }
        let buffer = dynamic_get_allocated_buffer(*specs)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.blob.as_ptr().add(offset),
                buffer.get_buffer().cpu_addr(),
                specs.size as usize,
            );
        }
        Ok(buffer)
    }
}
