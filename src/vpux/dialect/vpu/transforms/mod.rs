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

pub mod adjust_memory_space;
pub mod adjust_memory_space_for_shv_ops;
pub mod convert_op_to_dma_for_performant_execution;
pub mod ensure_nce_ops_size_requirements;
pub mod pipelines;
pub mod recompute_sparsity_ptrs;
pub mod sparsify_weights;
// ZDEC2/GQA RECONCILE: the tiling family + EfficientIROrder
// (stage28-mnist session) — dump-proven corpus no-ops / the
// positional-effect check with the derivational decline proofs
pub mod efficient_ir_order;
pub mod tiling_strategy_assignment;
