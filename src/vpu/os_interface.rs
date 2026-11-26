//! OsInterface trait + OsInterfaceImp, translated 1:1 from
//! vpu_driver/source/os_interface/os_interface.hpp (89 lines) and
//! os_interface_imp.cpp (291 lines).
//!
//! Judgment call (ownership): the C++ OsInterface is a stateless singleton
//! accessed by reference (os_interface_imp.cpp:32-35 getInstance). The trait
//! methods in C++ are non-const because the interface is a mutable singleton;
//! the real state (fds, mapped pointers) lives with the callers. In Rust the
//! methods take `&self` — the null-device implementation (null_interface.rs)
//! carries state and uses RefCell interior mutability instead. The trait
//! object is shared via Arc<dyn OsInterface> so VPUDriverApi, VPUDevice and
//! VPUBufferObject can all hold it, mirroring the C++ reference members.

#![allow(dead_code)]

use std::ffi::CString;
use std::fs;
use std::io;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr;

use crate::log_e;

/// os_interface.hpp:19-23 — "/dev/accel/accel" (non-Android).
pub const DEV_ACCEL_PATH_: &str = "/dev/accel/accel";

/// os_interface.hpp:27-31 class OsFile.
pub trait OsFile {
    /// os_interface_imp.cpp:196-217 OsFileImp::write
    fn write(&mut self, in_: &[u8]) -> bool;
    /// os_interface_imp.cpp:219-238 OsFileImp::mmap
    fn mmap(&mut self) -> *mut c_void;
    /// os_interface_imp.cpp:240 OsFileImp::size
    fn size(&self) -> usize;
}

/// os_interface.hpp:41-64 class OsInterface.
pub trait OsInterface: Send + Sync {
    /// os_interface_imp.cpp:37-67 — open() + fstat guards: must be a char
    /// device (S_ISCHR) and not a hard link (st_nlink > 1). Returns the fd,
    /// or -1 on failure (NOT -errno).
    fn osi_open(&self, pathname: &str, flags: c_int, mode: libc::mode_t) -> c_int;
    /// os_interface_imp.cpp:69-71 — close(2), returns its return value.
    fn osi_close(&self, fd: c_int) -> c_int;
    /// os_interface_imp.cpp:73-75
    fn osi_fcntl(&self, fd: c_int, cmd: c_int) -> c_int;
    /// os_interface_imp.cpp:77-79 — raw ioctl(2): -1 + errno on failure.
    fn osi_ioctl(&self, fd: c_int, request: c_uint, arg: *mut c_void) -> c_int;
    /// os_interface_imp.cpp:81-83 — sysconf(_SC_PAGESIZE).
    fn osi_get_system_page_size(&self) -> usize;
    /// os_interface_imp.cpp:101-103 — raw mmap(2), MAP_FAILED on failure.
    fn osi_mmap(
        &self,
        addr: *mut c_void,
        size: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: libc::off_t,
    ) -> *mut c_void;
    /// os_interface_imp.cpp:105-107
    fn osi_munmap(&self, addr: *mut c_void, size: usize) -> c_int;
    /// os_interface_imp.cpp:85-99 — reads up to max_read_size bytes; "" on
    /// any failure.
    fn osi_read_file(&self, path: &Path, max_read_size: usize) -> String;
    /// os_interface_imp.cpp:109-120
    fn osi_create_directories(&self, path: &Path) -> bool;
    /// os_interface_imp.cpp:131-247 OsFileImp (open with O_NOFOLLOW +
    /// S_ISREG + nlink==1 guards).
    fn osi_open_with_exclusive_lock(
        &self,
        path: &Path,
        write_access: bool,
    ) -> Option<Box<dyn OsFile>>;
    /// os_interface_imp.cpp:258-265
    fn osi_open_with_shared_lock(&self, path: &Path, write_access: bool)
        -> Option<Box<dyn OsFile>>;
    /// os_interface_imp.cpp:267-289 — regular files only (DT_REG), fstatat
    /// per entry.
    fn osi_scan_dir(&self, path: &Path, f: &mut dyn FnMut(&str, &libc::stat));
    /// os_interface_imp.cpp:122-129
    fn osi_file_remove(&self, path: &Path) -> bool;
}

/// os_interface_imp.cpp:32-35 OsInterfaceImp::getInstance — the stateless
/// singleton. Zero-sized, so a plain static is exact.
pub struct OsInterfaceImp;

pub fn get_os_instance() -> &'static OsInterfaceImp {
    static INSTANCE: OsInterfaceImp = OsInterfaceImp;
    &INSTANCE
}

impl OsInterfaceImp {
    pub fn new() -> Self {
        OsInterfaceImp
    }
}

impl Default for OsInterfaceImp {
    fn default() -> Self {
        Self::new()
    }
}

impl OsInterface for OsInterfaceImp {
    // os_interface_imp.cpp:37-67
    fn osi_open(&self, pathname: &str, flags: c_int, mode: libc::mode_t) -> c_int {
        let c_path = match CString::new(pathname) {
            Ok(p) => p,
            Err(_) => return -1,
        };
        let fd = unsafe { libc::open(c_path.as_ptr(), flags, mode) };
        if fd == -1 {
            log_e!(
                "Failed to open {}, errno: {} ",
                pathname,
                io::Error::last_os_error()
            );
            return -1;
        }

        let mut fstat_info: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut fstat_info) } != 0 {
            log_e!("Failed to fstat on file {}", pathname);
            unsafe { libc::close(fd) };
            return -1;
        }

        if (fstat_info.st_mode & libc::S_IFMT) != libc::S_IFCHR {
            log_e!(
                "Failed to use {} because file is not a device file",
                pathname
            );
            unsafe { libc::close(fd) };
            return -1;
        }

        if fstat_info.st_nlink > 1 {
            log_e!(
                "Failed to use {} because file might be a hard link",
                pathname
            );
            unsafe { libc::close(fd) };
            return -1;
        }

        fd
    }

    // os_interface_imp.cpp:69-71
    fn osi_close(&self, fd: c_int) -> c_int {
        unsafe { libc::close(fd) }
    }

    // os_interface_imp.cpp:73-75
    fn osi_fcntl(&self, fd: c_int, cmd: c_int) -> c_int {
        unsafe { libc::fcntl(fd, cmd) }
    }

    // os_interface_imp.cpp:77-79
    fn osi_ioctl(&self, fd: c_int, request: c_uint, arg: *mut c_void) -> c_int {
        unsafe { libc::ioctl(fd, request as libc::c_ulong, arg) }
    }

    // os_interface_imp.cpp:81-83
    fn osi_get_system_page_size(&self) -> usize {
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }

    // os_interface_imp.cpp:85-99
    fn osi_read_file(&self, path: &Path, max_read_size: usize) -> String {
        let c_path = match CString::new(path.as_os_str().as_bytes()) {
            Ok(p) => p,
            Err(_) => return String::new(),
        };
        let fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
            )
        };
        if fd == -1 {
            log_e!(
                "Failed to open {:?}, errno: {}",
                path,
                io::Error::last_os_error()
            );
            return String::new();
        }
        let mut out = vec![0u8; max_read_size + 1];
        let off = unsafe { libc::read(fd, out.as_mut_ptr() as *mut c_void, max_read_size) };
        unsafe { libc::close(fd) };
        if off == -1 {
            log_e!("Failed to read, errno: {}", io::Error::last_os_error());
            return String::new();
        }
        // The C++ returns the full maxReadSize+1 buffer as a std::string
        // (NUL padded); callers parse numerically off the front. Keep the
        // same prefix + truncation at first NUL semantics via from_utf8_lossy
        // on the read prefix.
        let n = off as usize;
        String::from_utf8_lossy(&out[..n]).into_owned()
    }

    // os_interface_imp.cpp:101-103
    fn osi_mmap(
        &self,
        addr: *mut c_void,
        size: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: libc::off_t,
    ) -> *mut c_void {
        unsafe { libc::mmap(addr, size, prot, flags, fd, offset) }
    }

    // os_interface_imp.cpp:105-107
    fn osi_munmap(&self, addr: *mut c_void, size: usize) -> c_int {
        unsafe { libc::munmap(addr, size) }
    }

    // os_interface_imp.cpp:109-120
    fn osi_create_directories(&self, path: &Path) -> bool {
        match fs::create_dir_all(path) {
            Ok(()) => true,
            Err(e) => {
                // C++ fails only when nothing was created AND ec is set;
                // AlreadyExists-after-create maps to the success path.
                if path.is_dir() {
                    true
                } else {
                    log_e!("Failed to create directories, path: {:?}, ec: {}", path, e);
                    false
                }
            }
        }
    }

    // os_interface_imp.cpp:122-129
    fn osi_file_remove(&self, path: &Path) -> bool {
        match fs::remove_file(path) {
            Ok(()) => true,
            Err(e) => {
                log_e!("Failed to remove file, ec: {}", e);
                false
            }
        }
    }

    // os_interface_imp.cpp:249-256
    fn osi_open_with_exclusive_lock(
        &self,
        path: &Path,
        write_access: bool,
    ) -> Option<Box<dyn OsFile>> {
        let file = OsFileImp::new(path, write_access)?;
        if !file.is_open() || !file.exclusive_lock() {
            return None;
        }
        Some(Box::new(file))
    }

    // os_interface_imp.cpp:258-265
    fn osi_open_with_shared_lock(
        &self,
        path: &Path,
        write_access: bool,
    ) -> Option<Box<dyn OsFile>> {
        let file = OsFileImp::new(path, write_access)?;
        if !file.is_open() || !file.shared_lock() {
            return None;
        }
        Some(Box::new(file))
    }

    // os_interface_imp.cpp:267-289
    fn osi_scan_dir(&self, path: &Path, f: &mut dyn FnMut(&str, &libc::stat)) {
        let c_path = match CString::new(path.as_os_str().as_bytes()) {
            Ok(p) => p,
            Err(_) => return,
        };
        let dir = unsafe { libc::opendir(c_path.as_ptr()) };
        if dir.is_null() {
            log_e!(
                "Failed to open {:?}, errno: {}",
                path,
                io::Error::last_os_error()
            );
            return;
        }

        loop {
            let dirent = unsafe { libc::readdir(dir) };
            if dirent.is_null() {
                break;
            }
            let d_type = unsafe { (*dirent).d_type };
            if d_type != libc::DT_REG {
                continue;
            }

            let name_ptr = unsafe { (*dirent).d_name.as_ptr() };
            let name_len = unsafe { libc::strlen(name_ptr as *const c_char) };
            let name = String::from_utf8_lossy(unsafe {
                std::slice::from_raw_parts(name_ptr as *const u8, name_len)
            })
            .into_owned();

            // Posix struct stat is used because std::filesystem only shows
            // timestamp of last write (os_interface_imp.cpp:280-281).
            let dir_fd = unsafe { libc::dirfd(dir) };
            let c_name = match CString::new(name.as_bytes()) {
                Ok(n) => n,
                Err(_) => continue,
            };
            let mut sb: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstatat(dir_fd, c_name.as_ptr(), &mut sb, 0) } != 0 {
                continue;
            }

            f(&name, &sb);
        }

        unsafe { libc::closedir(dir) };
    }
}

/// os_interface_imp.cpp:131-247 class OsFileImp : public OsFile.
struct OsFileImp {
    write_access: bool,
    fd: c_int,
    mmap_ptr: *mut c_void,
    file_size: usize,
}

impl OsFileImp {
    // os_interface_imp.cpp:133-160
    fn new(path: &Path, write_access: bool) -> Option<OsFileImp> {
        let mut file = OsFileImp {
            write_access,
            fd: -1,
            mmap_ptr: libc::MAP_FAILED,
            file_size: 0,
        };

        let flags = if write_access {
            libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC | libc::O_EXCL
        } else {
            libc::O_RDONLY
        };

        let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
        file.fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                flags | libc::O_CLOEXEC | libc::O_NOFOLLOW,
                libc::S_IRUSR | libc::S_IRGRP,
            )
        };
        if file.fd == -1 {
            log_e!(
                "Failed to open file {:?}, errno: {}",
                path,
                io::Error::last_os_error()
            );
            return Some(file);
        }

        let mut fstat_info: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(file.fd, &mut fstat_info) } != 0
            || (fstat_info.st_mode & libc::S_IFMT) != libc::S_IFREG
            || fstat_info.st_nlink > 1
        {
            log_e!("Invalid file {:?}", path);
            unsafe { libc::close(file.fd) };
            file.fd = -1;
            return Some(file);
        }

        file.file_size = fstat_info.st_size as usize;
        Some(file)
    }

    // os_interface_imp.cpp:177
    fn is_open(&self) -> bool {
        self.fd != -1
    }

    // os_interface_imp.cpp:178-185
    fn exclusive_lock(&self) -> bool {
        let ret = unsafe { libc::flock(self.fd, libc::LOCK_EX | libc::LOCK_NB) };
        if ret == 0 {
            return true;
        }
        log_e!(
            "Failed get exclusive lock, errno: {}",
            io::Error::last_os_error()
        );
        false
    }

    // os_interface_imp.cpp:187-194
    fn shared_lock(&self) -> bool {
        let ret = unsafe { libc::flock(self.fd, libc::LOCK_SH | libc::LOCK_NB) };
        if ret == 0 {
            return true;
        }
        log_e!(
            "Failed to get shared lock, errno: {}",
            io::Error::last_os_error()
        );
        false
    }
}

impl OsFile for OsFileImp {
    // os_interface_imp.cpp:196-217
    fn write(&mut self, in_: &[u8]) -> bool {
        if in_.is_empty() {
            log_e!("Invalid pointer or size");
            return false;
        }

        let mut offset = 0usize;
        let mut remaining = in_.len();
        while remaining > 0 {
            let written = unsafe {
                libc::write(
                    self.fd,
                    in_.as_ptr().add(offset) as *const c_void,
                    remaining,
                )
            };
            if written == -1 {
                log_e!("Failed to write, errno: {}", io::Error::last_os_error());
                return false;
            }

            offset += written as usize;
            remaining -= written as usize;
        }

        self.file_size += offset;
        remaining == 0
    }

    // os_interface_imp.cpp:219-238
    fn mmap(&mut self) -> *mut c_void {
        if self.write_access {
            return ptr::null_mut();
        }

        if self.mmap_ptr != libc::MAP_FAILED {
            return self.mmap_ptr;
        }

        self.mmap_ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                self.file_size,
                libc::PROT_READ,
                libc::MAP_SHARED,
                self.fd,
                0,
            )
        };
        if self.mmap_ptr == libc::MAP_FAILED {
            log_e!(
                "Failed to map the file, errno: {}",
                io::Error::last_os_error()
            );
            return ptr::null_mut();
        }

        self.mmap_ptr
    }

    // os_interface_imp.cpp:240
    fn size(&self) -> usize {
        self.file_size
    }
}

// os_interface_imp.cpp:162-170 ~OsFileImp
impl Drop for OsFileImp {
    fn drop(&mut self) {
        if self.mmap_ptr != libc::MAP_FAILED {
            unsafe { libc::munmap(self.mmap_ptr, self.file_size) };
        }
        if self.is_open() {
            unsafe { libc::close(self.fd) };
        }
    }
}
