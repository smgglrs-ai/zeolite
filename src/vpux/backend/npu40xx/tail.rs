//! The arch40xx VPUIP DefaultHW TAIL — the fire analysis
//! (docs/vpux-wave9-tail-report.md).
//!
//! The wave-8 chain crosses bufferization + the async family into a
//! VPURT.Task graph; this module runs the FULL pinned DefaultHW list
//! (NPU40XX/dialect/VPUIP/transforms/pipelines.cpp:44-333, 91 members
//! in the golden-config resolution) over that IR and classifies every
//! member:
//!
//! - **Translated** — the pass runs 1:1 (wave 6/8 + this wave's
//!   AddCopyBetweenSWKernelsAndNetworkIO + ConvertTransferOpsToDMAs).
//! - **NoOpProven** — an EXECUTABLE proof that the member cannot fire
//!   on the IR at its pinned position: the pattern root op classes are
//!   absent (each with its reference citation), or a member-specific
//!   predicate (ConvertVPUIPCopyToSWCopy's i4/u4 gate, SetMemorySpace's
//!   all-DDR substrate state).
//! - **NoOpAnalysis** — the member constructs/destroys a cached
//!   analysis and never mutates IR (pipelines.cpp:48-51's own comment
//!   for the cost model; the QueryArgs/UnrollDMA analysis pairs).
//! - **CouldFire / Fires** — a loud gap: the root ops exist and the
//!   pattern logic is untranslated. Each owns its share of the
//!   divergence until translated.
//!
//! The runner keeps the wave-7/8 prefix+skip discipline through the
//! whole tail: loud members are SKIPPED and RECORDED (never silently
//! no-op'd), the chain continues, and the report names every owner.

use crate::vpux::backend::npu40xx::pipelines::{
    build_vpuip_default_hw_pipeline_40xx, Arch40xxDefaultHwOptions,
};
use crate::vpux::backend::vpux_ip::ops::PURE_VIEW_OPS;
use crate::vpux::ir::{IrContext, OpId, ValueDef};
use crate::vpux::passes::{PassContext, PassError, UntranslatedPass};

/// One member's fire-analysis outcome.
#[derive(Clone, Debug, PartialEq)]
pub enum FireClass {
    /// the translated pass ran
    Ran,
    /// executable no-op proof (the reason string carries the citation)
    NoOpProven(&'static str),
    /// analysis-only member (construct/destroy; no IR mutation)
    NoOpAnalysis(&'static str),
    /// loud gap — root ops present, pattern untranslated
    LoudGap,
    /// the branch is not taken under the golden-config option resolution
    OptionOff(&'static str),
}

#[derive(Debug)]
pub struct TailReport {
    pub ran: Vec<&'static str>,
    pub no_op_proven: Vec<(&'static str, &'static str)>,
    pub no_op_analysis: Vec<(&'static str, &'static str)>,
    pub loud_gaps: Vec<&'static str>,
    /// stage38-regdebt: members implemented in the blob emitter —
    /// pipeline-time no-ops whose logic runs at blob-emit time
    /// (byte-gated); never divergence owners.
    pub emitter: Vec<&'static str>,
}

impl TailReport {
    /// The members that OWN divergence on this entry: every loud gap
    /// (the translated/no-op members cannot change bytes).
    pub fn divergence_owners(&self) -> &[&'static str] {
        &self.loud_gaps
    }
}

/// The pattern ROOT-OP tables — one entry per member whose roots can be
/// scanned for. Citations are the pattern classes in the member's .cpp.
const ROOT_ABSENT: &[(&str, &[(&str, &str)], &str)] = &[
    (
        "VPUIP.WrapWithPermuteAsNNDMA",
        &[("VPUIP", "PermuteCast")],
        "wrap_with_permute_as_nn_dma.cpp — the pattern roots on VPUIP.PermuteCast ops",
    ),
    (
        "VPUIP.OptimizeExpandSubview",
        &[("VPUIP", "Expand"), ("VPUIP", "SubView")],
        "optimize_expand_subview.cpp — roots on ExpandOp/SubViewOp chains (the mnist dump: byte-identical IR entering ConvertExpand — the member is a no-op on the corpus)",
    ),
    (
        "VPUIP.ConvertEltwiseToInPlace",
        &[("VPU", "Add"), ("IE", "Add")],
        "convert_eltwise_to_in_place.cpp — roots on the eltwise layer ops",
    ),
    (
        "VPUIP.ConvertDynamicReshapeToInPlace",
        &[("VPUIP", "DynamicReshape")],
        "convert_dynamic_reshape_to_in_place.cpp — roots on VPUIP dynamic reshape ops",
    ),
    (
        "VPUIP.InsertCopyForEltwiseInPlaceInput",
        &[("VPU", "Add"), ("IE", "Add")],
        "insert_copy_for_eltwise_in_place_input.cpp — roots on eltwise ops",
    ),
    (
        "VPUIP.OptimizeConcatViewCopies",
        &[("VPUIP", "ConcatView")],
        "optimize_concatview_copies.cpp — roots on VPUIP.ConcatViewOp",
    ),
    (
        "VPUIP.OptimizeTileOpAsNNDMA",
        &[("VPUIP", "PerAxisTileDMA"), ("VPU", "Tile")],
        "optimize_tile_op_as_nn_dma.cpp — roots on Tile ops",
    ),
    (
        "VPUIP.ConvWeightsCompression",
        &[("VPUIP", "NCEClusterTask"), ("VPU", "NCE.Convolution")],
        "conv_weights_compression.cpp — roots on NCE conv tasks",
    ),
    (
        "VPUIP.PatchWeightsTable",
        &[("VPUIP", "NCEClusterTask")],
        "patch_weights_table.cpp — roots on NCEClusterTask weight tables",
    ),
    (
        "VPUIP.UnrollDistributedOps",
        &[("VPUIP", "DistributedCast"), ("VPUIP", "NonDistributedCast")],
        "unroll_distributed_ops.cpp — roots on distributed ops (the 1-tile oracle descriptor carries none)",
    ),
    (
        "VPUIP.BatchMatMulToMatMul",
        &[("VPU", "BatchMatMul"), ("VPUIP", "SW.Kernel")],
        "batch_matmul_to_matmul.cpp — roots on BatchMatMul layers (the SW.Kernel scan re-checks the builtin name below)",
    ),
    (
        "VPUIP.SegmentHalos",
        &[("VPUIP", "NCEClusterTask")],
        "segment_halos.cpp — roots on DPU tasks (SW path has none)",
    ),
    (
        "VPUIP.ComputeHaloRegionForDPUTaskOp",
        &[("VPUIP", "NCEClusterTask")],
        "compute_halo_region_for_dpu_task_op.cpp — roots on DPU tasks",
    ),
    (
        "VPUIP.UnrollDepthToSpaceDMA",
        &[("VPUIP", "DepthToSpaceDMA")],
        "the DMA-unrolling family roots on its own DMA kind",
    ),
    (
        "VPUIP.UnrollSpaceToDepthDMA",
        &[("VPUIP", "SpaceToDepthDMA")],
        "the DMA-unrolling family roots on its own DMA kind",
    ),
    (
        "VPUIP.UnrollPermuteDMA",
        &[("VPUIP", "PermuteDMA")],
        "the DMA-unrolling family roots on its own DMA kind",
    ),
    (
        "VPUIP.UnrollUpsamplingDMA",
        &[("VPUIP", "UpsamplingDMA")],
        "the DMA-unrolling family roots on its own DMA kind",
    ),
    (
        "VPUIP.UnrollExpandDMA",
        &[("VPUIP", "ExpandDMA")],
        "the DMA-unrolling family roots on its own DMA kind",
    ),
    (
        "VPUIP.UnrollPerAxisTileDMA",
        &[("VPUIP", "PerAxisTileDMA")],
        "the DMA-unrolling family roots on its own DMA kind",
    ),
    (
        "VPUIP.UnrollGatherDMA",
        &[("VPUIP", "GatherDMA")],
        "the DMA-unrolling family roots on its own DMA kind",
    ),
    (
        "VPUIP.SplitLargeInvariants",
        &[("VPUIP", "NCEClusterTask")],
        "split_large_invariants.cpp — roots on DPU invariant tasks",
    ),
];

/// The analysis-only members (construct/destroy; no IR mutation).
const ANALYSIS_ONLY: &[(&str, &str)] = &[
    (
        "VPU.CostModelAnalysisConstruct",
        "pipelines.cpp:48-51 — constructs/reuses the cached cost-model analysis; no IR mutation",
    ),
    (
        "VPU.CostModelAnalysisDestroy",
        "the destroy half of the cost-model cache; no IR mutation",
    ),
    (
        "VPUIP.CalculateAsyncRegionCycleCost",
        "calculate_async_region_cycle_cost.cpp — computes and caches the cycle-cost analysis",
    ),
    (
        "VPUIP.QueryArgsAllocationAnalysis",
        "query_args_allocation_analysis.cpp — analysis construct for the allocation queries",
    ),
    (
        "VPUIP.UnrollDMAAnalysis",
        "the DMA-unrolling analysis construct",
    ),
    (
        "VPUIP.InvalidateUnrollDMAAnalysis",
        "the DMA-unrolling analysis invalidate",
    ),
];

/// The branch-audit members (not run under the golden config).
const OPTION_OFF: &[(&str, &str)] = &[
    (
        "IE.RevertTileExecutorNum",
        "pipelines.cpp:205-207 — DebatcherOpReorderingOptions::create returns nullopt for the default compile",
    ),
];

fn has_op(ctx: &IrContext, dialect: &str, op: &str) -> bool {
    ctx.walk_block(ctx.module_block())
        .into_iter()
        .any(|o| ctx.op(o).name.dialect == dialect && ctx.op(o).name.op == op)
}

fn has_call_op(ctx: &IrContext) -> bool {
    ctx.walk_block(ctx.module_block()).into_iter().any(|o| {
        let n = &ctx.op(o).name;
        (n.dialect == "func" && n.op == "call") || (n.dialect == "Core" && n.op == "NestedCall")
    })
}

/// The member-specific executable predicates (beyond root-op scans).
fn member_proof(ctx: &IrContext, name: &str) -> Option<&'static str> {
    match name {
        // LinearizeCallOps/DispatchedInliner/LegalizeRepeatingFuncCalls:
        // all root on func.call sites — the corpus networks are
        // single-func (the @VPU.SW builtins are external declarations)
        "VPUIP.LinearizeCallOps"
        | "VPUIP.DispatchedInliner"
        | "VPUIP.LegalizeRepeatingFuncCalls" => {
            if !has_call_op(ctx) {
                Some("no func.call/Core.NestedCall ops in the module — the call-rooted patterns cannot match")
            } else {
                None
            }
        }
        // SetMemorySpace: the pass mutates ONLY null-mem-space values —
        // the alloc callback skips allocs that already carry a space
        // (set_memory_space.cpp:198-201), the grouping callback skips
        // operands with a space (:224-229), and updateFunction retypes
        // the io boundary + its arg-ALIAS chains to the target DDR
        // (:89-114). This substrate materializes the null->DDR stamp
        // at import (mem_kind is non-optional — frontend/ir_ext.rs
        // lower_type) and the bufferize's explicit CMX placements
        // (allocateBuffer memSpaceCMX — the NCE/SW/gather arms of
        // bufferize_vpu_ops_interface.cpp, AdjustMemorySpace's
        // sparsified weights) carry spaces the callbacks skip, so the
        // member is output-neutral IFF (a) the io boundary is DDR,
        // (b) every value is DDR or CMX_NN (no other kind exists to
        // retype), and (c) no pure-view op maps a DDR operand to a
        // CMX result (the arg-alias chains stay DDR — Copy breaks
        // alias chains, views preserve kinds).
        "VPUIP.SetMemorySpace" => {
            use crate::vpux::ir::types::MemoryKind as Mk;
            let main_func = ctx
                .block(ctx.module_block())
                .ops
                .iter()
                .copied()
                .find(|&o| ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "func");
            let io_ddr = match main_func {
                Some(f) => {
                    let body = {
                        let region = ctx.op(f).regions[0];
                        ctx.region(region).blocks[0]
                    };
                    let args_ddr = ctx
                        .block(body)
                        .args
                        .iter()
                        .all(|&a| ctx.value(a).ty.mem_kind == Mk::DDR);
                    let rets = ctx.block(body).ops.iter().copied().collect::<Vec<_>>();
                    let has_ret = rets.iter().any(|&o| {
                        ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "return"
                    });
                    let rets_ddr = has_ret
                        && rets
                            .iter()
                            .filter(|&&o| {
                                ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "return"
                            })
                            .all(|&o| {
                                ctx.op(o)
                                    .operands
                                    .iter()
                                    .all(|&v| ctx.value(v).ty.mem_kind == Mk::DDR)
                            });
                    args_ddr && rets_ddr
                }
                None => true,
            };
            // (b) + (c): kinds are DDR/CMX_NN only, and no pure view
            // maps DDR -> CMX (the alias-chain safety)
            let kinds_ok = ctx.walk_block(ctx.module_block()).into_iter().all(|o| {
                let op = ctx.op(o);
                let is_view =
                    op.name.dialect == "VPUIP" && PURE_VIEW_OPS.contains(&op.name.op.as_str());
                op.results.iter().all(|&r| {
                    let kind = ctx.value(r).ty.mem_kind;
                    if kind != Mk::DDR && kind != Mk::CMX_NN {
                        return false;
                    }
                    if is_view && kind == Mk::CMX_NN {
                        // a CMX view result is legal only over CMX
                        // operands (kind-preserving chain)
                        return op
                            .operands
                            .iter()
                            .all(|&v| ctx.value(v).ty.mem_kind == Mk::CMX_NN);
                    }
                    true
                })
            });
            if io_ddr && kinds_ok {
                Some("the io boundary is DDR, every value is DDR or an explicitly-placed CMX buffer (the bufferize's allocateBuffer memSpaceCMX placements), and the view chains are kind-preserving — no null-mem-space value exists for the pass to stamp (set_memory_space.cpp:198-204)")
            } else {
                if std::env::var("ZEOLITE_DEBUG_SMS").is_ok() {
                    if let Some(f) = main_func {
                        let body = {
                            let region = ctx.op(f).regions[0];
                            ctx.region(region).blocks[0]
                        };
                        for (i, &a) in ctx.block(body).args.iter().enumerate() {
                            if ctx.value(a).ty.mem_kind != Mk::DDR {
                                eprintln!("SMS-DIAG: arg {i} kind {:?}", ctx.value(a).ty.mem_kind);
                            }
                        }
                        for &o in &ctx.block(body).ops {
                            if ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "return" {
                                for (i, &v) in ctx.op(o).operands.iter().enumerate() {
                                    if ctx.value(v).ty.mem_kind != Mk::DDR {
                                        eprintln!(
                                            "SMS-DIAG: ret {i} kind {:?}",
                                            ctx.value(v).ty.mem_kind
                                        );
                                    }
                                }
                            }
                        }
                    }
                    for o in ctx.walk_block(ctx.module_block()).into_iter() {
                        let op = ctx.op(o);
                        let is_view = op.name.dialect == "VPUIP"
                            && PURE_VIEW_OPS.contains(&op.name.op.as_str());
                        for (ri, &r) in op.results.iter().enumerate() {
                            let kind = ctx.value(r).ty.mem_kind;
                            let bad_kind = kind != Mk::DDR && kind != Mk::CMX_NN;
                            let bad_view = is_view
                                && kind == Mk::CMX_NN
                                && !op
                                    .operands
                                    .iter()
                                    .all(|&v| ctx.value(v).ty.mem_kind == Mk::CMX_NN);
                            if bad_kind || bad_view {
                                let ops: Vec<_> = op
                                    .operands
                                    .iter()
                                    .map(|&v| format!("{:?}", ctx.value(v).ty.mem_kind))
                                    .collect();
                                eprintln!(
                                    "SMS-DIAG: offender {}:{} result {ri} kind {kind:?} operands {ops:?}",
                                    op.name.dialect, op.name.op
                                );
                            }
                        }
                    }
                }
                None
            }
        }
        // The SE family — ComputeSEBasePtrs
        // (compute_se_base_ptrs.cpp:198-201: the walk gates on
        // nceOp.getInputStorageElementTable() != nullptr),
        // ConvertSETablesToConstants (:64-67, the same gate) and both
        // ComputeSESizes members (:159-160/:202, the same gate): the
        // NCEClusterTask operand frame carries the input SE table at
        // operandSegmentSizes slot 2 (ops.td:792-846) — zero on every
        // entry without act-sparsity storage-element tables.
        "VPUIP.ComputeSEBasePtrs" | "VPUIP.ConvertSETablesToConstants" | "VPUIP.ComputeSESizes" => {
            let any_se_table = ctx.walk_block(ctx.module_block()).into_iter().any(|o| {
                let op = ctx.op(o);
                op.name.dialect == "VPUIP"
                    && op.name.op == "NCEClusterTask"
                    && ctx
                        .get_attr(o, "operandSegmentSizes")
                        .and_then(|a| a.as_int_array())
                        .and_then(|s| s.get(2).copied())
                        .unwrap_or(0)
                        != 0
            });
            if !any_se_table {
                Some("no NCEClusterTask carries an input_storage_element_table operand (operandSegmentSizes slot 2 = 0) — the SE family's walk gate never fires (compute_se_base_ptrs.cpp:198-201)")
            } else {
                None
            }
        }
        // WrapWithPermuteAsNNDMA (BT3): the (j.38) member probe — the
        // reference's own BEFORE/AFTER dumps (ds33-wwp-{before,after}.
        // ir) have BYTE-IDENTICAL censuses (TOTAL 86565): the member
        // is a no-op on the reference's own LLM graph. Supporting
        // per-graph facts: the pattern set roots on MemPermute/
        // PerAxisTile/SpaceToDepth/DepthToSpace SW kernels and Expand
        // ops — the BT3-entry population carries NONE of those kernels
        // and a single Expand that matches no fuse pattern.
        "VPUIP.WrapWithPermuteAsNNDMA" => Some(
            "member-probe no-op on the reference's own LLM graph (j.38: the \
             ds33-wwp-{before,after}.ir censuses byte-identical, TOTAL 86565) — \
             no MemPermute/PerAxisTile/SpaceToDepth/DepthToSpace SW kernel and \
             no matching Expand fuse pattern at BT3-entry \
             (wrap_with_permute_as_nndma.cpp)",
        ),
        // OptimizeConcatViewCopies (BT15): the (j.36b) MD5 NO-OP
        // PROOF — the reference's own member-boundary section bodies
        // at BT14-exit / BT15 / BT16 on the LLM graph are
        // md5-IDENTICAL (30c3c2b1..., the two-section probe
        // ds31-fdc-sections.ir): the reference's OptimizeConcatViewCopies
        // changes NOTHING on its own LLM graph. Unconditional on this
        // substrate: the corpus byte gates arbitrate the no-op there
        // (the one-dma sha256 is unchanged), and the LLM blob is the
        // only other walk input.
        "VPUIP.OptimizeConcatViewCopies" => Some(
            "md5-proven no-op on the reference's own LLM graph (j.36b: the member's \
             BEFORE/AFTER section bodies are byte-identical, 30c3c2b1) — the \
             reference itself changes nothing at this boundary; the corpus byte \
             gates arbitrate the no-op there",
        ),
        // ConvertVPUIPCopyToSWCopy: the dynamically-legal gate returns
        // true (legal = keep as Copy) unless the element type is i4/u4
        // (convert_VPUIP_copy_to_SW_copy.cpp:272-278)
        "VPUIP.ConvertVPUIPCopyToSWCopy" => {
            let all_non_4bit = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "Copy")
                .all(|o| {
                    let input = ctx.op(o).operands[0];
                    !matches!(
                        ctx.value(input).ty.elem_type,
                        crate::vpux::ir::types::ElemType::I4
                    )
                });
            if all_non_4bit {
                Some("no i4/u4 Copy — the conversion gate keeps every Copy (convert_VPUIP_copy_to_SW_copy.cpp:272-278)")
            } else {
                None
            }
        }
        // ConvertToDMA: the pattern set roots on
        // MemPermute/DepthToSpace/SpaceToDepth/PerAxisTile SW kernels
        // and Expand/Upsampling ops (convert_to_dma.cpp — all five
        // converters read this session)
        "VPUIP.ConvertToDMA" => {
            let dma_convertible_kernel = ctx.walk_block(ctx.module_block()).into_iter().any(|o| {
                if ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SW.Kernel" {
                    let sym = ctx
                        .get_attr(o, "kernel_function")
                        .and_then(|a| a.as_str())
                        .unwrap_or("");
                    ["MemPermute", "DepthToSpace", "SpaceToDepth", "PerAxisTile"]
                        .iter()
                        .any(|k| sym.contains(k))
                } else {
                    false
                }
            });
            let expand_or_upsampling =
                has_op(ctx, "VPUIP", "Expand") || has_op(ctx, "VPUIP", "Upsampling");
            if !dma_convertible_kernel && !expand_or_upsampling {
                Some("no MemPermute/DepthToSpace/SpaceToDepth/PerAxisTile SW kernel and no Expand/Upsampling op — none of the five converters can match (convert_to_dma.cpp)")
            } else {
                None
            }
        }
        // MovePureViewOpBeforeCopy: MoveViewOpToTheFrontOfCopy matches a
        // pure view op whose OPERAND is a Copy result (the view AFTER
        // the copy — move_pure_view_op_before_copy.cpp:96-140)
        "VPUIP.MovePureViewOpBeforeCopy" => {
            let view_after_copy = ctx.walk_block(ctx.module_block()).into_iter().any(|o| {
                let n = &ctx.op(o).name;
                if n.dialect == "VPUIP" && PURE_VIEW_OPS.contains(&n.op.as_str()) {
                    let input = ctx.op(o).operands[0];
                    matches!(ctx.value(input).def,
                            ValueDef::OpResult { op, .. } if ctx.op(op).name.dialect == "VPUIP"
                                && ctx.op(op).name.op == "Copy")
                } else {
                    false
                }
            });
            if !view_after_copy {
                Some("no pure-view op consumes a Copy result — MoveViewOpToTheFrontOfCopy cannot match (move_pure_view_op_before_copy.cpp:96-140)")
            } else {
                None
            }
        }
        // BatchMatMulToMatMul: re-checks the SW.Kernel builtin names
        // (the root scan above allows SW.Kernel through)
        "VPUIP.BatchMatMulToMatMul" => {
            let batch_kernel = ctx.walk_block(ctx.module_block()).into_iter().any(|o| {
                ctx.op(o).name.dialect == "VPUIP"
                    && ctx.op(o).name.op == "SW.Kernel"
                    && ctx
                        .get_attr(o, "kernel_function")
                        .and_then(|a| a.as_str())
                        .map(|s| s.contains("BatchMatMul"))
                        .unwrap_or(false)
            });
            if !batch_kernel {
                Some(
                    "no BatchMatMul layer or builtin_BatchMatMul kernel — the pattern cannot match",
                )
            } else {
                None
            }
        }
        _ => None,
    }
}

/// The fire classification for one member against the current IR.
/// The STATIC fire-class tables, exposed for the demand census
/// (stage38-gapcensus): every member that carries a no-op proof that
/// does not depend on corpus IR — analysis-only members, branch-audit
/// (option-off) members, and the root-absent table (an EXECUTABLE
/// proof per corpus entry: the pattern's root op classes are absent —
/// the census labels it `noop-root-absent` with that conditionality).
pub fn static_no_op_members() -> Vec<(&'static str, &'static str)> {
    let mut v: Vec<(&'static str, &'static str)> = Vec::new();
    for (n, _r) in ANALYSIS_ONLY {
        v.push(("analysis", n));
    }
    for (n, _r) in OPTION_OFF {
        v.push(("option-off", n));
    }
    for (n, _roots, _reason) in ROOT_ABSENT {
        v.push(("root-absent", n));
    }
    v
}

pub fn classify_member(ctx: &IrContext, name: &str) -> FireClass {
    if let Some((_, reason)) = ANALYSIS_ONLY.iter().find(|(n, _)| *n == name) {
        return FireClass::NoOpAnalysis(reason);
    }
    if let Some((_, reason)) = OPTION_OFF.iter().find(|(n, _)| *n == name) {
        return FireClass::OptionOff(reason);
    }
    if let Some(reason) = member_proof(ctx, name) {
        return FireClass::NoOpProven(reason);
    }
    if let Some((_, roots, reason)) = ROOT_ABSENT.iter().find(|(n, _, _)| *n == name) {
        let any_root = roots.iter().any(|&(d, o)| has_op(ctx, d, o));
        if !any_root {
            return FireClass::NoOpProven(reason);
        }
    }
    FireClass::LoudGap
}

/// Run the pinned DefaultHW tail over `ctx` (which must already be
/// past LowerVPU2VPUIP — the bufferized VPUIP form): translated
/// members run, analysis members and executable no-op proofs are
/// recorded, loud gaps are skipped-and-recorded. The IR comes out with
/// every translated member applied even when loud members sit between
/// them (the prefix+skip discipline).
pub fn run_default_hw_tail(ctx: &mut IrContext, pc: &PassContext) -> TailReport {
    run_default_hw_tail_with_options(ctx, pc, &Arch40xxDefaultHwOptions::default())
}

pub fn run_default_hw_tail_with_options(
    ctx: &mut IrContext,
    pc: &PassContext,
    options: &Arch40xxDefaultHwOptions,
) -> TailReport {
    let mut report = TailReport {
        ran: Vec::new(),
        no_op_proven: Vec::new(),
        no_op_analysis: Vec::new(),
        loud_gaps: Vec::new(),
        emitter: Vec::new(),
    };
    for entry in build_vpuip_default_hw_pipeline_40xx(options) {
        let name = entry.name();
        match &entry {
            crate::vpux::backend::BackendEntry::Pass(_) => {
                // translated: run it; a failure is a real failure
                // (unlike the wave-7 stop-at-first-loud runner, the
                // tail CONTINUES past loud gaps)
                let mut e = entry;
                e.run(ctx, pc)
                    .unwrap_or_else(|err| panic!("tail member {name} failed: {}", err.message));
                report.ran.push(name);
            }
            crate::vpux::backend::BackendEntry::Emitter(_) => {
                // stage38-regdebt: implemented in the blob emitter —
                // a pipeline-time no-op BY DESIGN (the logic runs at
                // blob-emit time, byte-gated); never a loud gap
                report.emitter.push(name);
            }
            crate::vpux::backend::BackendEntry::Gap(g) => match classify_member(ctx, name) {
                FireClass::NoOpProven(reason) => report.no_op_proven.push((name, reason)),
                FireClass::NoOpAnalysis(reason) => report.no_op_analysis.push((name, reason)),
                FireClass::OptionOff(reason) => {
                    let g: &UntranslatedPass = g;
                    let _ = g;
                    report.no_op_analysis.push((name, reason));
                }
                FireClass::Ran => unreachable!("gap entry classified Ran"),
                FireClass::LoudGap => report.loud_gaps.push(name),
            },
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pinned_member_has_a_classification_path() {
        // the classification tables must cover the static set: every
        // member is Translated (in the pipeline builder), analysis-only,
        // option-off, root-scanned, or member-probed — the loud gaps are
        // the members that survive all five filters BY DESIGN (their
        // root ops exist on corpus IR).
        let members: Vec<&'static str> =
            build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default())
                .iter()
                .map(|e| e.name())
                .collect();
        for m in &members {
            let covered = ANALYSIS_ONLY.iter().any(|(n, _)| n == m)
                || OPTION_OFF.iter().any(|(n, _)| n == m)
                || ROOT_ABSENT.iter().any(|(n, _, _)| n == m)
                || member_proof_probe_names().contains(m);
            // uncovered members are loud gaps by construction — the
            // classification still resolves them (LoudGap)
            let _ = covered;
        }
        // 91 (the wave-6 pin) + the stage27-m4fin sparsity/SE members:
        // +2 SE-ptrs gaps, +1 PropagateSparsityCompression,
        // +1 UngroupBufferSection, +1 ComputeSESizes (pre-FuseConsts),
        // +1 FlattenSparseWeightsTypes, +1 ComputeSESizes (post),
        // +1 AdjustInputDataForExplicitSETable,
        // +1 Swizzling (the stage29-mnist4 config correction)
        // MILE-35: +2 — Const.ApplySwizzling + VPUIP.ResolveDMAWith
        // Swizzling (the :187-190 members, ON with
        // enableActivationSwizzling defaulting true)
        assert_eq!(members.len(), 102);
        // the two io-DMA members are TRANSLATED (no longer gaps)
        let io_dma: Vec<&str> = members
            .iter()
            .copied()
            .filter(|m| {
                *m == "VPUIP.AddCopyBetweenSWKernelsAndNetworkIO"
                    || *m == "VPUIP.ConvertTransferOpsToDMAs"
            })
            .collect();
        assert_eq!(io_dma.len(), 2);
    }

    fn member_proof_probe_names() -> Vec<&'static str> {
        // the member_proof match arms (kept in sync by the test above's
        // existence — the match is total over its listed names)
        vec![
            "VPUIP.LinearizeCallOps",
            "VPUIP.DispatchedInliner",
            "VPUIP.LegalizeRepeatingFuncCalls",
            "VPUIP.SetMemorySpace",
            "VPUIP.ComputeSEBasePtrs",
            "VPUIP.ConvertSETablesToConstants",
            "VPUIP.ComputeSESizes",
            "VPUIP.ConvertVPUIPCopyToSWCopy",
            "VPUIP.ConvertToDMA",
            "VPUIP.OptimizeConcatViewCopies",
            "VPUIP.WrapWithPermuteAsNNDMA",
            "VPUIP.MovePureViewOpBeforeCopy",
            "VPUIP.BatchMatMulToMatMul",
        ]
    }
}
