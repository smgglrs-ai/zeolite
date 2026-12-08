//! zeolite library surface (Stage 7a): the crate is lib+bin so the
//! `zeolite-l0` cdylib (tools/zeolite-l0) can link the translated L0 API
//! layer. src/main.rs is the CLI consumer of this library.

pub mod alloc_profile;
pub mod bench;
pub mod bo;
pub mod bookend;
pub mod cmd;
pub mod device;
pub mod elf;
pub mod elf_parser;
pub mod fw;
pub mod kg_i4;
pub mod l0;
pub mod npu_vm;
pub mod onnx;
pub mod ov_model;
pub mod uapi;
pub mod vcl;
pub mod vpu;
pub mod vpux;
pub mod vpux_hpi;
pub mod vpux_loader;
pub mod vpux_utils;
pub mod workload;
pub mod workload_attn;
pub mod workload_decode;
pub mod workload_dpu;
pub mod workload_dpu_gen;
pub mod workload_dpu_mm;
pub mod workload_layer;
pub mod workload_rope;
pub mod workload_shave;
pub mod workload_shave_act;
pub mod workload_softmax;
