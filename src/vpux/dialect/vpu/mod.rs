//! The VPU dialect surface (wave 5): op names/builders + the isSupported /
//! fit checks the IE→VPU conversion and the cost-model interfaces sit on,
//! translated 1:1 from `npu_compiler/src/vpux_compiler/tblgen/vpux/compiler/
//! dialect/VPU/` (.td defs) and `src/vpux_compiler/src/dialect/VPU/`
//! (semantic .cpp).
//!
//! Corpus-scoped as always: the ops the five compilable goldens need to
//! cross the IE→VPU boundary (convert-layers-to-VPU patterns), plus the
//! NCE op names the ConvertIEToVPUNCE strategy dispatches on (registry
//! entries + isSupported surface; the NCE conversion patterns themselves
//! are a recorded multi-session gap — weight tables, PPE, sparsity).
//!
//! NOTE on async (mission item: "the async wrapping each op becomes
//! async.execute + async.wait"): in THIS reference revision the wrapping
//! is NOT part of IE→VPU — it happens at the VPUIP stage
//! (`VPUIP::buildAsyncSchedulingPipeline`,
//! dialect/VPUIP/transforms/pipelines.cpp:23-28: MoveDeclarationsToTop →
//! WrapIntoAsyncRegions → MoveViewOpsIntoAsyncRegions →
//! MoveWaitResultToAsyncBlockArgs, inside LowerVPU2VPUIP, wave 6). The
//! wave-3 substrate (`OpBuilder::create_with_body`, the
//! `async.execute`/`async.await` names in core/async_deps_info.rs) is the
//! consumer surface and is already shaped for it; translating
//! wrap_into_async_regions.cpp here would violate the pinned-position
//! rule (it operates on VPUIP bufferized ops, which do not exist yet).

pub mod is_supported;
pub mod nce;
pub mod nce_sparsity;
pub mod ops;
pub mod transforms;
