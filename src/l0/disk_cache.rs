//! source/ext/disk_cache.{cpp,hpp} — L0::DiskCache (1:1). Cache file
//! layout: `[blob][compatibility string][Footer]`; the footer digest is the
//! chained HashCity digest (configuration hash over compat string + footer
//! header, final hash over the blob).
//!
//! Judgment call (ownership): the C++ mmap's the cache file and hands the
//! mapping to BlobContainer; the Rust BlobContainer owns a Vec, so getBlob
//! copies the payload out of the mapping (osiOpenWithSharedLock + mmap +
//! footer validation are translated exactly; only the final hand-off
//! copies).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::l0::hash_function::{HashCity, DIGEST_LENGTH};
use crate::log_e;
use crate::log_m;
use crate::vpu::log::LOGM_CACHE;
use crate::vpu::os_interface::OsInterface;

use crate::elf_parser::BlobContainer;
use crate::l0::compiler::vcl_compiler_properties_t;
use crate::l0::driver::DRIVER_VERSION;
use crate::l0::graph::ze_graph_desc_2_t;

/// disk_cache.hpp:27-45 DiskCacheFileFormat::Footer — packed, 24 + 64 bytes
/// (digest is HashCity::DigestLength = 80 hex chars; 24 + 80 = 104).
#[repr(C)]
pub struct Footer {
    pub magic: [u8; 8],
    pub version: u32,
    pub size: u32,
    pub blob_end_offset: u64,
    pub digest: [u8; DIGEST_LENGTH],
}

/// disk_cache.hpp:29-31.
pub const EXPECTED_MAGIC: [u8; 8] = *b"NPUCACHE";
pub const EXPECTED_VERSION: u32 = 1;

impl Footer {
    /// disk_cache.hpp:40-42 isValid.
    fn is_valid(&self) -> bool {
        self.magic == EXPECTED_MAGIC
            && self.version == EXPECTED_VERSION
            && self.size == std::mem::size_of::<Footer>() as u32
    }
}

/// disk_cache.cpp:50-71 computeFooterDigest.
fn compute_footer_digest(footer: &Footer, blob: &[u8], compat: &[u8]) -> [u8; DIGEST_LENGTH] {
    let mut hash = HashCity::new();
    if !compat.is_empty() {
        hash.update_configuration_hash(compat);
    }
    // Hash only the header fields (everything before digest), digest itself
    // is not part of its own input.
    let header_len = std::mem::offset_of!(Footer, digest);
    let header =
        unsafe { std::slice::from_raw_parts(footer as *const Footer as *const u8, header_len) };
    hash.update_configuration_hash(header);
    let digest_str = hash.final_(blob);

    let mut digest = [0u8; DIGEST_LENGTH];
    digest.copy_from_slice(digest_str.as_bytes());
    digest
}

/// disk_cache.cpp:73-84 DiskCacheFileFormat::makeFooter.
pub fn make_footer(blob_end_offset: u64, blob: &[u8], compat: &[u8]) -> Footer {
    let mut footer = Footer {
        magic: EXPECTED_MAGIC,
        version: EXPECTED_VERSION,
        size: std::mem::size_of::<Footer>() as u32,
        blob_end_offset,
        digest: [0; DIGEST_LENGTH],
    };
    footer.digest = compute_footer_digest(&footer, blob, compat);
    footer
}

/// disk_cache.cpp:86-95 DiskCacheFileFormat::verify.
pub fn verify_footer(footer: &Footer, blob: &[u8], compat: &[u8]) -> bool {
    if !footer.is_valid() {
        return false;
    }
    compute_footer_digest(footer, blob, compat) == footer.digest
}

/// disk_cache.cpp:97-107 getCacheDir.
fn get_cache_dir() -> PathBuf {
    match std::env::var("HOME") {
        Ok(home) if !home.is_empty() => Path::new(&home).join(".cache/ze_intel_npu_cache"),
        _ => std::env::current_dir()
            .unwrap_or_default()
            .join(".cache/ze_intel_npu_cache"),
    }
}

/// disk_cache.cpp:109-120 getCacheMaxSize.
fn get_cache_max_size() -> usize {
    if let Ok(env) = std::env::var("ZE_INTEL_NPU_CACHE_SIZE") {
        // std::from_chars: on error val stays 0 (the C++ default-init).
        return env.trim().parse::<usize>().unwrap_or(0);
    }
    4 * 1024 * 1024 * 1024
}

/// disk_cache.hpp:72-107 class DiskCache.
pub struct DiskCache {
    os_infc: Arc<dyn OsInterface>,
    cache_path: PathBuf,
    /// setMaxSize mutates through the shared reference (zex_driver.cpp:14),
    /// so the size is atomic.
    max_size: std::sync::atomic::AtomicUsize,
}

impl DiskCache {
    /// disk_cache.cpp:122-146 DiskCache(OsInterface&).
    pub fn new(os_infc: Arc<dyn OsInterface>) -> DiskCache {
        let mut max_size = get_cache_max_size();
        if max_size == 0 {
            crate::log_w!("Cache size is set to 0, disabling cache");
            return DiskCache {
                os_infc,
                cache_path: PathBuf::new(),
                max_size: std::sync::atomic::AtomicUsize::new(max_size),
            };
        }

        let cache_path = get_cache_dir();
        if cache_path.as_os_str().is_empty() {
            crate::log_w!("Cache path is empty, disabling cache");
            return DiskCache {
                os_infc,
                cache_path: PathBuf::new(),
                max_size: std::sync::atomic::AtomicUsize::new(max_size),
            };
        }

        if !os_infc.osi_create_directories(&cache_path) {
            crate::log_w!("Failed to create cache directory, disabling cache");
            return DiskCache {
                os_infc,
                cache_path: PathBuf::new(),
                max_size: std::sync::atomic::AtomicUsize::new(max_size),
            };
        }

        log_m!(
            LOGM_CACHE,
            "Cache is initialized, path: {}, max size: {}",
            cache_path.display(),
            max_size
        );
        DiskCache {
            os_infc,
            cache_path,
            max_size: std::sync::atomic::AtomicUsize::new(max_size),
        }
    }

    pub fn set_max_size(&self, size: usize) {
        self.max_size
            .store(size, std::sync::atomic::Ordering::SeqCst);
    }
    pub fn get_max_size(&self) -> usize {
        self.max_size.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// disk_cache.cpp:148-159 getCacheSize.
    pub fn get_cache_size(&self) -> usize {
        if self.cache_path.as_os_str().is_empty() {
            crate::log_w!("Cache path is empty, disabling cache");
            return 0;
        }
        let mut size = 0usize;
        let osi = self.os_infc.clone();
        let mut add = |name: &str, stat: &libc::stat| {
            let _ = name;
            size += stat.st_size as usize;
        };
        osi.osi_scan_dir(&self.cache_path, &mut add);
        size
    }

    /// disk_cache.cpp:161-207 computeKey.
    pub fn compute_key(
        &self,
        desc: &ze_graph_desc_2_t,
        vcl_prop: Option<&vcl_compiler_properties_t>,
    ) -> String {
        if self.cache_path.as_os_str().is_empty() {
            return String::new();
        }

        let mut hash = HashCity::new();
        let driver_version = DRIVER_VERSION;
        hash.update_configuration_hash(&driver_version.to_le_bytes());
        if let Some(prop) = vcl_prop {
            let id = unsafe {
                if prop.id.is_null() {
                    &b""[..]
                } else {
                    std::ffi::CStr::from_ptr(prop.id).to_bytes()
                }
            };
            hash.update_configuration_hash(id);
            // &vclProp->version — one 4-byte hash input (major, minor).
            let mut version_bytes = [0u8; 4];
            version_bytes[..2].copy_from_slice(&prop.version.major.to_le_bytes());
            version_bytes[2..].copy_from_slice(&prop.version.minor.to_le_bytes());
            hash.update_configuration_hash(&version_bytes);
            hash.update_configuration_hash(&prop.supported_opsets.to_le_bytes());
        }
        hash.update_configuration_hash(&desc.format.to_le_bytes());

        if !desc.pBuildFlags.is_null() {
            let flags = unsafe { std::ffi::CStr::from_ptr(desc.pBuildFlags) };
            hash.update_configuration_hash(flags.to_bytes());
        }
        hash.update_configuration_hash(&desc.flags.to_le_bytes());

        // ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH in the pNext chain redirects the
        // final hash to the caller-provided hash value.
        unsafe {
            if !desc.pNext.is_null() {
                let stype = *(desc.pNext as *const u32);
                if stype == ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH {
                    let input_hash =
                        &*(desc.pNext as *const crate::l0::graph::ze_graph_input_hash_t);
                    return hash.final_(&input_hash.hash.to_le_bytes());
                }
            }
        }

        let input = unsafe { std::slice::from_raw_parts(desc.pInput, desc.inputSize) };
        hash.final_(input)
    }

    /// disk_cache.cpp:209-273 getBlob.
    pub fn get_blob(&self, key: &str) -> Option<Arc<BlobContainer>> {
        if self.cache_path.as_os_str().is_empty() {
            return None;
        }

        let data_path = self.cache_path.join(key);
        let mut file = self.os_infc.osi_open_with_shared_lock(&data_path, false)?;
        if file.size() <= std::mem::size_of::<Footer>() {
            crate::log_w!(
                "Cache missed using {} key: File is too small to hold the footer, removing it",
                key
            );
            // Remove without setting exclusive lock (vs setBlob).
            self.os_infc.osi_file_remove(&data_path);
            return None;
        }

        let map = file.mmap();
        if map.is_null() {
            crate::log_w!("Cache missed using {} key: Failed to mmap file", key);
            return None;
        }

        // Payload is everything before the footer: blob + compatibility string.
        let payload_size = file.size() - std::mem::size_of::<Footer>();
        let file_ptr = map as *const u8;

        // Copy the footer out of the mapping, it is not guaranteed to be aligned.
        let mut footer: Footer = unsafe { std::mem::zeroed() };
        unsafe {
            std::ptr::copy_nonoverlapping(
                file_ptr.add(payload_size) as *const Footer,
                &mut footer,
                1,
            );
        }

        // blobEndOffset must leave at least one blob byte and must not exceed
        // the payload.
        if footer.blob_end_offset == 0 || footer.blob_end_offset > payload_size as u64 {
            crate::log_w!(
                "Cache missed using {} key: Invalid blob end offset, removing it",
                key
            );
            self.os_infc.osi_file_remove(&data_path);
            return None;
        }

        let blob_size = footer.blob_end_offset as usize;
        let compat_size = payload_size - blob_size;
        let (blob_bytes, compat_bytes): (Vec<u8>, Vec<u8>) = unsafe {
            (
                std::slice::from_raw_parts(file_ptr, blob_size).to_vec(),
                std::slice::from_raw_parts(file_ptr.add(blob_size), compat_size).to_vec(),
            )
        };

        if !verify_footer(&footer, &blob_bytes, &compat_bytes) {
            crate::log_w!(
                "Cache missed using {} key: Invalid footer or checksum, removing it",
                key
            );
            self.os_infc.osi_file_remove(&data_path);
            return None;
        }

        log_m!(LOGM_CACHE, "Cache hit using {} key", key);
        let mut blob = BlobContainer::with_backing_store(blob_bytes);
        blob.compatibility_string = String::from_utf8_lossy(&compat_bytes).into_owned();
        Some(Arc::new(blob))
    }

    /// disk_cache.cpp:275-303 removeLeastUsedFiles.
    fn remove_least_used_files(&self, exp_size: usize) -> usize {
        let mut sorted_files: std::collections::BTreeMap<i64, Vec<String>> = Default::default();
        {
            let osi = self.os_infc.clone();
            let mut scan = |name: &str, stat: &libc::stat| {
                // Posix struct stat is used because std::filesystem only shows
                // timestamp of last write.
                sorted_files
                    .entry(stat.st_atime as i64)
                    .or_default()
                    .push(name.to_string());
            };
            osi.osi_scan_dir(&self.cache_path, &mut scan);
        }

        let mut removed_size = 0usize;
        for (_, filenames) in sorted_files {
            for filename in filenames {
                let file_path = self.cache_path.join(&filename);
                let file_size = match self.os_infc.osi_open_with_exclusive_lock(&file_path, false) {
                    Some(f) => f.size(),
                    None => continue,
                };
                if !self.os_infc.osi_file_remove(&file_path) {
                    continue;
                }
                log_m!(LOGM_CACHE, "Removed: {}, size: {}", filename, file_size);
                removed_size += file_size;
                if removed_size >= exp_size {
                    return removed_size;
                }
            }
        }
        removed_size
    }

    /// disk_cache.cpp:305-360 setBlob.
    pub fn set_blob(&self, key: &str, blob: Arc<BlobContainer>) -> Arc<BlobContainer> {
        if self.cache_path.as_os_str().is_empty() {
            return blob;
        }
        if blob.size() == 0 {
            return blob;
        }

        let compat = blob.compatibility_string.clone();
        // Compatibility string and footer (which includes the digest) are
        // stored after blob.
        let metadata_size = compat.len() + std::mem::size_of::<Footer>();
        if blob.size() > usize::MAX - metadata_size {
            return blob;
        }
        let cached_blob_size = blob.size() + metadata_size;
        let mut cache_size = self.get_cache_size();
        let max_size = self.get_max_size();

        if cached_blob_size > max_size {
            return blob;
        } else if cache_size + cached_blob_size > max_size {
            cache_size -= self.remove_least_used_files(cache_size + cached_blob_size - max_size);
        }

        let dst_path = self.cache_path.join(key);
        let mut file = match self.os_infc.osi_open_with_exclusive_lock(&dst_path, true) {
            Some(f) => f,
            None => return blob,
        };
        if !file.write(blob.bytes()) {
            self.os_infc.osi_file_remove(&dst_path);
            return blob;
        }
        if !compat.is_empty() && !file.write(compat.as_bytes()) {
            self.os_infc.osi_file_remove(&dst_path);
            return blob;
        }

        let footer = make_footer(blob.size() as u64, blob.bytes(), compat.as_bytes());
        if !file.write(unsafe {
            std::slice::from_raw_parts(
                &footer as *const Footer as *const u8,
                std::mem::size_of::<Footer>(),
            )
        }) {
            self.os_infc.osi_file_remove(&dst_path);
            return blob;
        }

        cache_size += cached_blob_size;
        log_m!(
            LOGM_CACHE,
            "Cache set {} key, data size: {}, cache size: {}",
            key,
            blob.size(),
            cache_size
        );

        drop(file);

        match self.get_blob(key) {
            Some(new_blob) => new_blob,
            None => {
                log_e!("Failed to read back cached blob for key {}\n", key);
                blob
            }
        }
    }
}

// disk_cache.hpp uses ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH from
// ze_graph_ext.h:100.
use crate::l0::graph::ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footer_layout_pins() {
        // disk_cache.hpp:61-70 static_asserts.
        assert_eq!(std::mem::size_of::<Footer>(), 24 + DIGEST_LENGTH);
        assert_eq!(std::mem::offset_of!(Footer, magic), 0);
        assert_eq!(std::mem::offset_of!(Footer, version), 8);
        assert_eq!(std::mem::offset_of!(Footer, size), 12);
        assert_eq!(std::mem::offset_of!(Footer, blob_end_offset), 16);
        assert_eq!(std::mem::offset_of!(Footer, digest), 24);
    }

    #[test]
    fn footer_roundtrip_and_tamper() {
        let blob = b"the blob bytes".to_vec();
        let compat = b"compat=string".to_vec();
        let footer = make_footer(blob.len() as u64, &blob, &compat);
        assert!(footer.is_valid());
        assert!(verify_footer(&footer, &blob, &compat));

        // Any tamper breaks the digest.
        let mut bad = footer.clone_via_bytes();
        bad.blob_end_offset += 1;
        assert!(!verify_footer(&bad, &blob, &compat));
        let mut bad_blob = blob.clone();
        bad_blob[0] ^= 1;
        assert!(!verify_footer(&footer, &bad_blob, &compat));
        // Wrong magic/version/size also fails.
        let mut bad = footer.clone_via_bytes();
        bad.magic[0] = b'X';
        assert!(!bad.is_valid());
        let mut bad = footer.clone_via_bytes();
        bad.version = 2;
        assert!(!bad.is_valid());
    }

    #[test]
    fn empty_compat_is_skipped() {
        // computeFooterHash: compatSize == 0 → no updateConfigurationHash.
        let blob = b"b".to_vec();
        let f1 = make_footer(1, &blob, b"");
        assert!(verify_footer(&f1, &blob, b""));
        assert!(!verify_footer(&f1, &blob, b"x"));
    }
}

impl Footer {
    fn clone_via_bytes(&self) -> Footer {
        let mut f: Footer = unsafe { std::mem::zeroed() };
        unsafe {
            std::ptr::copy_nonoverlapping(self as *const Footer, &mut f, 1);
        }
        f
    }
}
