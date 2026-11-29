//! Give the cdylib the soname libopenvino_intel_npu_compiler.so — the
//! library name the OpenVINO NPU plugin dlopens (the C++ target
//! vpux_compiler_l0 produces exactly this file).

fn main() {
    println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libopenvino_intel_npu_compiler.so");
}
