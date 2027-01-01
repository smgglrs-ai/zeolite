//! The arch40xx VPU DefaultHW pipeline (wave 7): the ~57-member pass
//! sequence that runs between IE→VPU conversion and LowerVPU2VPUIP —
//! THE divergence-ledger stage 1 (docs/vpux-wave6-report.md).
//!
//! `pipelines` holds the PINNED flattened order with the golden-config
//! option resolution and the three entry kinds (translated pass /
//! self-checking no-op proof / loud gap); the translated members:
//! `adjust_memory_space` (the NCE CMX-copy insertion),
//! `convert_op_to_dma_for_performant_execution` (the Gather→GatherDMA
//! performant conversion) and `ensure_nce_ops_size_requirements` (the
//! NCE IC/output-size legality).

pub mod add_explicit_padding_before_nce_permute;
pub mod adjust_for_optimized_layers;
pub mod adjust_memory_space;
pub mod adjust_memory_space_for_shv_ops;
pub mod cmx_concat;
pub mod concat_repeating_blocks_outlining;
pub mod convert_op_to_dma_for_performant_execution;
pub mod detect_in_place_eltwise;
pub mod efficient_ir_order;
// MNIST2 RECONCILE: the Convert/view swap (the input chain's owner)
pub mod ensure_nce_ops_size_requirements;
pub mod move_convert_around_viewlike_ops;
pub mod move_view_ops_to_vf;
pub mod optimize_concat;
pub mod optimize_shared_input_copy_for_concat;
pub mod pipelines;
pub mod recompute_sparsity_ptrs;
pub mod sparsify_weights;
pub mod split_nce_ops_onto_workloads;
pub mod tiling_strategy_assignment;
pub mod vf_tiling;
