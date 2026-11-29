//! The zeolite vcl compiler cdylib: exports the translated vcl C ABI
//! (src/vcl/bridge.rs) with the soname the OpenVINO NPU plugin dlopens.

pub use zeolite::vcl::bridge::*;
