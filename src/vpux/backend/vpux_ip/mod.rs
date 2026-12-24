//! The VPUIP dialect surface (wave 6): the op inventory the backend
//! lowering builds and rewrites — the AsyncLayerOpInterface task family,
//! the pure-view family, the declaration family — plus the async
//! scheduling passes (translated 1:1) and the pinned VPUIP pipeline
//! builders (dialect/VPUIP/transforms/pipelines.cpp).
//!
//! Reference tree (npu_compiler/src/vpux_compiler/src, 82,153 l):
//! `dialect/VPUIP/IR/` (ops.td 2.8k l, ops.cpp, ops_interfaces.cpp),
//! `dialect/VPUIP/transforms/` (the pass set), and the wave-6 pipeline
//! decomposition:
//!
//! - `conversion/pipelines.cpp:38-58` `buildLowerVPU2VPUIPPipeline` —
//!   the VPU→VPUIP bufferization (the op conversions happen INSIDE
//!   OneShotBufferizeVPU2VPUIP's type-conversion patterns:
//!   bufferize_vpu_ops_interface / _nce_ops_interface / _sw_ops_interface
//!   / _tensor_slice_ops_interface), then the bounded-buffer + net-result
//!   alloc/copy insertion.
//! - `dialect/VPUIP/transforms/pipelines.cpp` — the four sub-pipelines
//!   (async-scheduling / hardware-adaptation / dma-unrolling /
//!   optimize-copies).
//! - `NPU40XX/dialect/VPUIP/transforms/pipelines.cpp` — arch40xx
//!   DefaultHW (the full backend pass order) + memory allocation.
//! - `NPU40XX/conversion/pipelines.cpp` — buildLowerVPUIP2ELFPipeline
//!   (VPUIP → VPUMI40XX → VPUASM → NPUReg40XX → ELF).

pub mod add_copy_between_swkernels_and_network_io;
pub mod add_placeholder_fetch_dmas_pwlm;
pub mod add_start_barrier;
pub mod assign_shv_logical_task_index;
pub mod async_scheduling;
pub mod barrier_optimization;
pub mod batch_matmul_to_matmul;
// MILE-43: the hardware-adaptation view→declaration world (BT48/49/
// 53/54 — the (j.47) root of the whole remaining blob diff)
pub mod break_data_flow;
pub mod calculate_async_region_cycle_cost;
pub mod convert_allocations_to_declarations;
pub mod convert_async_ops_to_tasks;
pub mod convert_copy_to_dma;
pub mod convert_func_args_to_declarations;
pub mod convert_view_ops_to_declarations;
// MNIST/GQA RECONCILE: the MemPermute SwKernel -> PermuteDMA
// conversion (zdec7 — the 40XX arm + the
// isLegalAndBeneficialConvertToDMA gate, corpus-scoped)
pub mod convert_to_dma;
// MNIST2 RECONCILE: the Expand -> ConcatView decomposition (member 420)
pub mod convert_expand;
pub mod feasible_allocation;
pub mod flatten_sparse_weights_types;
pub mod fuse_constants;
pub mod fuse_last_copy;
pub mod move_pure_view_op_before_copy;
pub mod ops;
pub mod optimize_async_deps;
// GQA6 RECONCILE: TileActShaveKernelTask (the run tiling — the gqa
// task-set owner, stage31-gqa6) + UnrollSwKernel (the
// per-run task split, NPU40XX :158)
pub mod optimize_convert_dma;
pub mod optimize_copies;
// ZDEC10 RECONCILE: NEW module (the parallel-copy sibling fusion —
// the zdec2 8-vs-2 cos/sin copy owner)
pub mod optimize_dma_copies;
pub mod optimize_parallel_copies;
// LFM ROUND 20 (THE 2→5 WINDOWING): the optimize-copies sub-pipeline's
// BT15 member — the FFN-gating per-tile rebuild (the (j.36b) correction:
// the DS md5 no-op was DS-only; the LFM graph fires the
// OptimizeDDR2DDRCopyInputsOfConcatView arm 16x)
pub mod optimize_concat_view_copies;
// LFM ROUND 21 (THE (j.38) CORRECTION): BT3 — the layer-0 conv-add
// Expand -> ExpandDMA fusion (the LFM graph FIRES FuseExpandWithCopy's
// FP16 arm; the DS-era member-probe no-op was DS-only — the naming-
// artifact trap, twice proven)
pub mod wrap_with_permute_as_nndma;
// LFM ROUND 21: the ExpandDMA descriptor/port stamping (the
// dma-unrolling member — the downstream of BT3's product)
pub mod unroll_expand_dma;
// MILE-31 (b): the DDR2DDR-copy-into-concat fusion (the (j.36)
// family continuation — fuse_ddr_copies_into_concats.cpp, 176 l)
pub mod fuse_ddr_copies_into_concats;
pub mod optimize_subview_copies;
pub mod patch_weights_table;
// MILE-35: the late const-content swizzle materialization
// (Const.ApplySwizzling — the reference's pipelines.cpp:187 member,
// ON with enableActivationSwizzling defaulting true)
pub mod apply_swizzling;
// MILE-35: the swizzled-buffer flat-DMA conversion
// (VPUIP.ResolveDMAWithSwizzling — pipelines.cpp:188)
pub mod pipelines;
pub mod propagate_sparsity_compression;
pub mod resolve_dma_with_swizzling;
pub mod split_large_invariants;
pub mod static_allocation;
pub mod swizzling;
pub mod tile_act_shave_kernel;
pub mod ungroup_sparse_buffers;
pub mod unroll_sw_kernel;
// ZDEC8 RECONCILE: NEW module (the run-tiling pass)
pub mod tile_act_shave_kernel_task;
// ZDEC8 RECONCILE: NEW module (the per-run task unroll)
// ZDEC8 RECONCILE: NEW module (the softmax run-attrs rewrite)
pub mod update_sw_kernel_params;
pub use add_copy_between_swkernels_and_network_io::AddCopyBetweenSWKernelsAndNetworkIOPass;
pub use convert_copy_to_dma::ConvertTransferOpsToDMAsPass;
