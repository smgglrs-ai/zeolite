//! ShaveCodeGen — the corpus-scoped translation
//! (src/vpux_compiler/src/ShaveCodeGen/, ~11k lines across passes/ +
//! analysis/ + ops_interfaces.cpp).
//!
//! ## What the reference's ShaveCodeGen IS
//!
//! Two distinct surfaces:
//!
//! 1. **The on-the-fly compilation pipeline** —
//!    `ShaveCodeGen::buildShaveCodeGenPipelineVPUIP`
//!    (conversion/pipelines.cpp:131-170), gated on
//!    `enableShaveCodeGen` (core/pipelines_options.hpp:297-298,
//!    default **FALSE** — the golden config does NOT run it). Its 19
//!    members (ShaveCodeGen/passes/): early_codegen_capsule_fusion,
//!    encapsulate_codegen_ops, wrap_in_kernel_region,
//!    rewrite_in_destination_style, move_kernel_results_to_arguments,
//!    flatten_eltwise_kernel, compute_segmentation_axes,
//!    linalg_tile_and_fuse_sw_layers, parametric_capsule_tiling,
//!    split_codegen_capsules, outline_codegen_capsules,
//!    specialize_sw_kernels, shave_kernel_simplify,
//!    lower_math_to_shave_intrinsics, adapt_llvm_funcs_for_shave,
//!    shave_stack_allocation, one_shot_bufferize_sw_kernels,
//!    deduplicate_sw_kernels — the MLIR-to-LLVM-IR-to-shave-asm
//!    compilation of SW.Kernel bodies. NOT TRANSLATED: the golden
//!    config never runs it (the option gate is executable proof).
//!
//! 2. **The precompiled-kernel delivery path** (what the goldens
//!    carry): the SW.Kernel's kernel bytes come from
//!    `ShaveBinaryResources` (act_kernels/shave_binary_resources.cpp)
//!    — a resource map keyed `<kernelPath>_elf`, populated from the
//!    **linked-in object libraries** `act_shave_kernels_lib` +
//!    `rt_kernel_lib` (act_kernels/CMakeLists.txt:14-17, built from
//!    sw_runtime_kernels/ by the EXTERNAL SHAVE toolchain at compiler
//!    BUILD time). The ELF-lowering reads them through
//!    `ELF::getKernelELF(op, kernelPath, {".text"})`:
//!    - `VPUASM::DeclareKernelTextOp::serialize`
//!      (VPUASM/ops/declare_kernel_text.cpp:14-17) appends the kernel
//!      ELF's `.text` section bytes → the blob's `shave.text`
//!      (1kB-aligned, VPUX_SHAVE_ALIGNMENT);
//!    - `DeclareKernelDataOp` → `shave.data` (the kernel ELF's
//!      `.data`);
//!    - `VPUASM::KernelParamsOp` → `shave.params` (the
//!      sw_params::MemRefData argument blob — DERIVABLE FROM THE IR,
//!      translated in [`shave_params`]);
//!    - the act-shave runtime (`shave.runtime`, the nnActEntry
//!      management runtime) — the same resource lineage.
//!
//! ## THE HONEST BOUNDARY (the VPUNN treatment)
//!
//! The `shave.text` / `shave.data` / `shave.runtime` BYTES are only
//! producible by the external SHAVE toolchain (the closed
//! LLVM-based shave compiler that builds sw_runtime_kernels at
//! compiler-build time). The rope golden's kernel: code_size
//! **0x1130** (4400 B of compiled text; the `shave.text` section is
//! 0x11b0 — the text + the 0x80 tail), `shave.data` 0x80,
//! `shave.runtime` 0x2372. This module cannot regenerate those bytes
//! — the same class of boundary VPUNN got (the prebuilt cost-model
//! tables): the DELIVERY mechanism is translated, the byte PRODUCER
//! is not. Everything else the shave tasks need IS translated:
//! - the params blob: [`shave_params`] (the sw_kernel_rewriter.cpp
//!   MemRefData serialization, gated against the golden rope);
//! - the range/invocation descriptors: elf_out/task_sections.rs
//!   (wave 12 + the fin session — the masks now EXACT);
//! - code_size: remains 0 on our chain with the boundary named (the
//!   golden's 0x1130 is the compiled text's size —
//!   `getBinarySize` = getKernelELF(...).size(),
//!   declare_kernel_text.cpp:18-20).
//!
//! The golden-rope decode this module is gated against
//! (shave.params, 488 B): four 40-B `sw_params::MemRefData`
//! (common_types.h:102-117, packed) — the CURRENT layout, unlike the
//! conv golden's 36-B form (its compiler build predates it; the
//! shave-golden-decode doc's note) — + an 8-B word (1) + the
//! per-tensor dims (i32[n], memory order) + strides (i64[n], bits)
//! arrays + the 136-B release-descriptor zero tail.

pub mod shave_params;
pub mod shave_resources;
