//! The vcl C ABI golden driver (`zeolite vpux-golden`).
//!
//! This is the ORACLE side of the equivalence harness: it dlopens the
//! REAL compiler (libopenvino_intel_npu_compiler_loader.so, compiler id
//! fb82376a2ea = npu_compiler 0ce4ad625, the exact revision this repo
//! cites) and compiles an OV IR pair into the golden blob the Rust
//! translation must eventually reproduce byte-for-byte. The vcl ABI types
//! are the 1:1 ones from src/l0/compiler.rs (translated from
//! npu_driver_compiler.h); this driver is the standalone counterpart of
//! the L0 compiler path — it loads from an explicit path (the harness
//! cache) instead of the driver library directory, exactly like the
//! reverse-engineering harness it replaces (zoracle_attn.cpp).
//!
//! The marshalling of xml+bin into model_ir_data is
//! vpux::frontend::marshal_ov_ir (xml_deserializer.cpp:76-160).

use std::ffi::{c_void, CString};
use std::time::Instant;

use crate::l0::compiler::*;
use crate::vpux::frontend::marshal_ov_ir;

/// The loader library shipped with the linux-npu-driver 1.39.1 release
/// (extracted under the zeolite cache). Override with
/// ZEOLITE_VCL_LIB for other checkouts.
pub fn default_loader_path() -> String {
    std::env::var("ZEOLITE_VCL_LIB").unwrap_or_else(|_| {
        "/home/fdupont/.cache/zeolite/ov-libs/deb/usr/lib/x86_64-linux-gnu/libopenvino_intel_npu_compiler_loader.so".into()
    })
}

pub struct GoldenCompiler {
    handle: *mut c_void,
    compiler: vcl_compiler_handle_t,
    log: vcl_log_handle_t,
    api_version: vcl_version_info_t,
    /// The compiler properties' version — the model-serializer version the
    /// xml_deserializer's stream header must carry (model_preprocessor.cpp:
    /// 533 `currentAPIVersion = compilerProp.version`, :557 the stream
    /// check). NOT the same as the vcl API version (7.10).
    serializer_version: vcl_version_info_t,
}

unsafe impl Send for GoldenCompiler {}

#[derive(Debug)]
pub struct GoldenOutput {
    pub blob: Vec<u8>,
    /// vclExecutableCreate wall time (the perf baseline entry).
    pub compile_seconds: f64,
    pub compiler_version: (u16, u16),
}

impl GoldenCompiler {
    /// vclCompilerCreate for the NPU40XX target (the first translation
    /// arch): device_id 0x643E (Lunar Lake -> NPU4000), revision 0xFFFF,
    /// one tile — the exact descriptor the oracle harness passes.
    pub fn create(loader_path: Option<&str>) -> Result<GoldenCompiler, String> {
        let path = loader_path
            .map(|p| p.to_string())
            .unwrap_or_else(default_loader_path);
        let c_path = CString::new(path.clone()).map_err(|e| e.to_string())?;
        const RTLD_LAZY: i32 = 1;
        const RTLD_LOCAL: i32 = 0;
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe { std::ffi::CStr::from_ptr(libc::dlerror()) };
            return Err(format!("dlopen {path}: {}", err.to_string_lossy()));
        }

        unsafe fn sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
            let c = CString::new(name).unwrap();
            let p = unsafe { libc::dlsym(handle, c.as_ptr()) };
            if p.is_null() {
                return Err(format!("dlsym {name} failed"));
            }
            Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
        }

        let get_version: PfnVclGetVersion =
            unsafe { sym(handle, "vclGetVersion").map_err(|e| format!("{e} (vclGetVersion)"))? };
        let mut api = vcl_version_info_t::default();
        let mut comp = vcl_version_info_t::default();
        let rc = unsafe { get_version(&mut api, &mut comp) };
        if rc != VCL_RESULT_SUCCESS {
            return Err(format!("vclGetVersion = {rc:#x}"));
        }

        let compiler_create: PfnVclCompilerCreate = unsafe {
            sym(handle, "vclCompilerCreate").map_err(|e| format!("{e} (vclCompilerCreate)"))?
        };
        let mut cdesc = vcl_compiler_desc_t {
            version: api,
            debug_level: VCL_LOG_DEBUG,
        };
        let mut ddesc = vcl_device_desc_t {
            size: std::mem::size_of::<vcl_device_desc_t>() as u64,
            device_id: 0x643E, // Lunar Lake -> NPU4000
            revision: 0xFFFF,
            tile_count: 1,
        };
        let mut compiler: vcl_compiler_handle_t = std::ptr::null_mut();
        let mut logh: vcl_log_handle_t = std::ptr::null_mut();
        let rc = unsafe { compiler_create(&mut cdesc, &mut ddesc, &mut compiler, &mut logh) };
        if rc != VCL_RESULT_SUCCESS {
            return Err(format!("vclCompilerCreate = {rc:#x}"));
        }

        // model_preprocessor.cpp:533 — the model-serializer version comes
        // from the compiler PROPERTIES (vclCompilerGetProperties), not the
        // vcl API version.
        let get_props: PfnVclCompilerGetProperties = unsafe {
            sym(handle, "vclCompilerGetProperties")
                .map_err(|e| format!("{e} (vclCompilerGetProperties)"))?
        };
        let mut props = vcl_compiler_properties_t {
            id: std::ptr::null(),
            version: vcl_version_info_t::default(),
            supported_opsets: 0,
        };
        let rc = unsafe { get_props(compiler, &mut props) };
        if rc != VCL_RESULT_SUCCESS {
            return Err(format!("vclCompilerGetProperties = {rc:#x}"));
        }
        Ok(GoldenCompiler {
            handle,
            compiler,
            log: logh,
            api_version: api,
            serializer_version: props.version,
        })
    }

    /// vclLogHandleGetString — the compiler log (diagnostics on failure).
    pub fn log_string(&self) -> String {
        let logstr: PfnVclLogHandleGetString =
            match unsafe { sym_or_err(self.handle, "vclLogHandleGetString") } {
                Ok(f) => f,
                Err(_) => return String::new(),
            };
        if self.log.is_null() {
            return String::new();
        }
        let mut n: usize = 0;
        if unsafe { logstr(self.log, &mut n, std::ptr::null_mut()) } != VCL_RESULT_SUCCESS || n == 0
        {
            return String::new();
        }
        let mut buf = vec![0u8; n + 1];
        if unsafe { logstr(self.log, &mut n, buf.as_mut_ptr() as *mut _) } != VCL_RESULT_SUCCESS {
            return String::new();
        }
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }

    pub fn api_version(&self) -> vcl_version_info_t {
        self.api_version
    }

    /// vclExecutableCreate + vclExecutableGetSerializableBlob over the
    /// marshalled OV IR. `options` is the compiler options string ("" for
    /// the default-hw-mode pipeline — the harness baseline).
    pub fn compile(&self, xml: &[u8], bin: &[u8], options: &str) -> Result<GoldenOutput, String> {
        let ir = marshal_ov_ir(
            (self.serializer_version.major, self.serializer_version.minor),
            xml,
            bin,
        );
        let c_options = CString::new(options).map_err(|e| e.to_string())?;

        let exe_create: PfnVclExecutableCreate =
            unsafe { sym_or_err(self.handle, "vclExecutableCreate")? };
        let exe_destroy: PfnVclExecutableDestroy =
            unsafe { sym_or_err(self.handle, "vclExecutableDestroy")? };
        let get_blob: PfnVclExecutableGetSerializableBlob =
            unsafe { sym_or_err(self.handle, "vclExecutableGetSerializableBlob")? };

        let mut edesc = vcl_executable_desc_t {
            model_ir_data: ir.as_ptr(),
            model_ir_size: ir.len() as u64,
            options: c_options.as_ptr(),
            options_size: c_options.to_bytes().len() as u64,
        };
        let mut executable: vcl_executable_handle_t = std::ptr::null_mut();
        let t0 = Instant::now();
        let rc = unsafe { exe_create(self.compiler, edesc, &mut executable) };
        let compile_seconds = t0.elapsed().as_secs_f64();
        if rc != VCL_RESULT_SUCCESS {
            return Err(format!(
                "vclExecutableCreate = {rc:#x}\n=== compiler log ===\n{}=== end log ===",
                self.log_string()
            ));
        }

        let mut blob_size: u64 = 0;
        let rc = unsafe { get_blob(executable, std::ptr::null_mut(), &mut blob_size) };
        if rc != VCL_RESULT_SUCCESS {
            unsafe { exe_destroy(executable) };
            return Err(format!("vclExecutableGetSerializableBlob(size) = {rc:#x}"));
        }
        let mut blob = vec![0u8; blob_size as usize];
        let rc = unsafe { get_blob(executable, blob.as_mut_ptr(), &mut blob_size) };
        unsafe { exe_destroy(executable) };
        if rc != VCL_RESULT_SUCCESS {
            return Err(format!("vclExecutableGetSerializableBlob(data) = {rc:#x}"));
        }
        blob.truncate(blob_size as usize);
        Ok(GoldenOutput {
            blob,
            compile_seconds,
            compiler_version: (self.api_version.major, self.api_version.minor),
        })
    }
}

impl Drop for GoldenCompiler {
    fn drop(&mut self) {
        let destroy: Option<PfnVclCompilerDestroy> = unsafe {
            let c = CString::new("vclCompilerDestroy").unwrap();
            let p = libc::dlsym(self.handle, c.as_ptr());
            if p.is_null() {
                None
            } else {
                Some(unsafe { std::mem::transmute_copy::<*mut c_void, PfnVclCompilerDestroy>(&p) })
            }
        };
        if let Some(destroy) = destroy {
            unsafe { destroy(self.compiler) };
        }
    }
}

unsafe fn sym_or_err<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = unsafe { libc::dlsym(handle, c.as_ptr()) };
    if p.is_null() {
        return Err(format!("dlsym {name} failed"));
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loader_path_is_overridable() {
        // The harness pins the library location; the env override is the
        // escape hatch for other compiler checkouts.
        std::env::set_var("ZEOLITE_VCL_LIB", "/nonexistent/libvcl.so");
        assert_eq!(default_loader_path(), "/nonexistent/libvcl.so");
        std::env::remove_var("ZEOLITE_VCL_LIB");
        assert!(default_loader_path().ends_with("libopenvino_intel_npu_compiler_loader.so"));
    }
}
