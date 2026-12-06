//! The VPUIP op families the backend lowering dispatches on —
//! tablegen-transcribed name sets with the interface membership each
//! pass filters by.
//!
//! Citations are `tblgen/vpux/compiler/dialect/VPUIP/ops.td` def lines +
//! `src/vpux_compiler/src/dialect/VPUIP/IR/ops_interfaces.cpp` for the
//! interface predicates.

use crate::vpux::ir::{IrContext, OpId};

/// The `VPUIP_TaskOp` class members (ops.td:44-62 — the class attaches
/// `VPUIP_AsyncLayerOpInterface` + `VPUIP_LayerOpInterface` +
/// `VPUIP_TaskOpInterface` to every derived op). These are the ops
/// `WrapIntoAsyncRegions` wraps into `async.execute` regions and
/// `ConvertAsyncOpsToTasks` later lowers into `VPURT.Task` bodies.
pub const ASYNC_LAYER_OPS: &[&str] = &[
    "NNDMA",           // ops.td:68
    "PermuteDMA",      // ops.td:167
    "GatherDMA",       // ops.td:232
    "ConvertDMA",      // ops.td:329
    "DecompressDMA",   // ops.td:392 (VPUIP_DecompressDMAOp)
    "CompressDMA",     // ops.td:480 (VPUIP_CompressDMAOp)
    "SyncDMA",         // ops.td:553
    "ReadOnlyDMA",     // ops.td:602
    "NCEClusterTask",  // ops.td:758
    "SW.Kernel",       // ops.td:1135
    "SpaceToDepthDMA", // ops.td:1319
    "PerAxisTileDMA",  // ops.td:1382
    "DepthToSpaceDMA", // ops.td:1445
    "ExpandDMA",       // ops.td:2316
    "UpsamplingDMA",   // ops.td:2380 (VPUIP_UpsamplingDMAOp)
    "BarProgDMA",      // ops.td:2651
    "FetchDMA",        // ops.td:2702
    "EnqueueDMA",      // ops.td:2753
    "SkipDMA",         // ops.td:2804
    // WAVE-8: the AsyncLayerOpModelForDMA REDIRECT
    // (dialect/VPUIP/IR/ops.cpp:746-757 redirectOpInterfacesForVPUIP —
    // attachInterface on VPUIP::CopyOp:749, TimestampOp:750,
    // ExpandOp:756; GatherDMA/DepthToSpaceDMA/PermuteDMA/ExpandDMA are
    // already TaskOp-class members above). The wave-6 surface missed
    // these: without Copy, the net-result copies (AddBuffersForNetResults)
    // stay unwrapped and ConvertAsyncOpsToTasks' RemoveWait fails on
    // their awaits.
    "Copy",      // ops.cpp:749
    "Timestamp", // ops.cpp:750
    "Expand",    // ops.cpp:756
];

/// ops_interfaces.cpp:363-366 `VPUIP::isPureViewOp` —
/// `isa<ViewLikeOpInterface, MultiViewOpInterface, GroupedViewOpInterface>
/// && !isa<VPUIP::LayerOpInterface>` — over the VPUIP dialect the members
/// are the view ops of ops.td (the LayerOpInterface filter excludes the
/// task ops, which are never view ops, so the second clause is vacuous
/// over this set — kept in the predicate for fidelity).
pub const PURE_VIEW_OPS: &[&str] = &[
    "DistributedCast",      // ops.td:1512
    "NonDistributedCast",   // ops.td:1545
    "SubView",              // ops.td:1578
    "ConcatView",           // ops.td:1656
    "PermuteCast",          // ops.td:1694
    "QuantizeCast",         // ops.td:1755
    "GenericReshape",       // ops.td:1791
    "ShapeCast",            // ops.td:1947
    "View",                 // ops.td:2245
    "Expand",               // ops.td:2275
    "ExtractFlatSlice",     // ops.td:2447
    "GroupBoundedBuffer",   // ops.td:2527 (GroupedViewOpInterface)
    "UngroupBoundedBuffer", // ops.td:2567 (GroupedViewOpInterface)
];

/// The `DeclarationOp` native-trait members over the backend dialects
/// (core/ops_interfaces.td:53 def DeclarationOp; the trait is attached in
/// each dialect's ops.td) + `memref::AllocOp` — the op set
/// `Core::MoveDeclarationsToTopPass` moves to the function top
/// (core/utils/declaration_utils.cpp:12-32).
pub const DECLARATION_OPS: &[(&str, &str)] = &[
    ("const", "Declare"),       // const/ops.td:40 (VPUIP-side too: const.Declare)
    ("VPURT", "DeclareBuffer"), // VPURT/ops.td:69
    ("VPURT", "DeclareVirtualBarrier"), // VPURT/ops.td:128
    ("VPURT", "Alloc"),         // VPURT/ops.td:301
    ("VPURT", "AllocDistributed"), // VPURT/ops.td:329
    ("VPUIP", "StaticAlloc"),   // VPUIP/ops.td:1827
    ("memref", "alloc"),        // declaration_utils.cpp:17 explicit
];

/// ops_interfaces.cpp:363-366 `VPUIP::isPureViewOp` (see PURE_VIEW_OPS).
pub fn is_pure_view_op(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "VPUIP" && PURE_VIEW_OPS.contains(&n.op.as_str())
}

/// declaration_utils.cpp:17 `op.hasTrait<DeclarationOp>() ||
/// isa<memref::AllocOp>` over the backend dialect surface.
pub fn is_declaration_op(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    DECLARATION_OPS
        .iter()
        .any(|&(d, o)| n.dialect == d && n.op == o)
}

/// The AsyncLayerOpInterface membership test (VPUIP_TaskOp class,
/// ops.td:44-62 — every member carries the interface).
pub fn is_async_layer_op(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "VPUIP" && ASYNC_LAYER_OPS.contains(&n.op.as_str())
}

/// VPUIPDialect::getExecutorAttrName (dialect.cpp:80,116-118 —
/// `constexpr StringLiteral executorAttrName = "VPUIP.executor"`): the
/// attr name both the layer op's `getExecutor()` and the async.execute
/// `setExecutor` read/write.
pub const EXECUTOR_ATTR_NAME: &str = "VPUIP.executor";

/// getTaskOpExecutor (ops_interfaces.cpp:313-321) — the layer op's
/// executor symbol = `stringifyEnum(task.getExecutorKind())`, the
/// per-op-kind constant each VPUIP_TaskOp class member declares
/// (ops.td `getExecutorKind` arms). This is what WrapIntoAsyncRegions
/// copies onto the wrapping async.execute — and what the scheduler's
/// attr-first exec_kind then reads (the ConcatView-headed tiled
/// regions: the attr, anchored at wrap time on the LAYER op, survives
/// the view ops MoveViewOpsIntoAsyncRegions moves in afterwards —
/// move_view_ops_into_async_regions.cpp:36-53 only clones pure view
/// deps INTO the region).
pub fn task_op_executor_symbol(ctx: &IrContext, op: OpId) -> Option<&'static str> {
    let n = &ctx.op(op).name;
    if n.dialect != "VPUIP" {
        return None;
    }
    Some(match n.op.as_str() {
        // ops.td:757/:1094 (VPUIP_NCEClusterTaskOp)
        "NCEClusterTask" => "DPU",
        // ops.td:1134/:1296 (VPUIP_SwKernelOp)
        "SW.Kernel" => "SHAVE_ACT",
        // the VPUIP_TaskOp DMA family (ops.td:141/:207/:303/... — every
        // *DMA member + the Copy/Timestamp/Expand redirects, ops.cpp:
        // 746-757) returns ExecutorKind::DMA_NN
        _ if ASYNC_LAYER_OPS.contains(&n.op.as_str()) => "DMA_NN",
        _ => return None,
    })
}

/// VPUIPDialect::setExecutor (dialect.cpp:85-89) — copy the layer's
/// executor symbol onto the wrapping async.execute op.
pub fn set_executor(ctx: &mut IrContext, exec_op: OpId, executor: crate::vpux::ir::Attribute) {
    ctx.set_attr(exec_op, EXECUTOR_ATTR_NAME, executor);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_op_family_is_the_async_layer_surface() {
        // wrap_into_async_regions.cpp walks VPUIP::AsyncLayerOpInterface —
        // on this substrate the interface membership is the VPUIP_TaskOp
        // class list (ops.td:44-62 attaches the interface; no other op in
        // ops.td references VPUIP_AsyncLayerOpInterface directly).
        assert!(ASYNC_LAYER_OPS.contains(&"NNDMA"));
        assert!(ASYNC_LAYER_OPS.contains(&"NCEClusterTask"));
        assert!(ASYNC_LAYER_OPS.contains(&"SW.Kernel"));
        // DPUTask/PPETask/SwKernelRun are NOT interface members (they live
        // inside task-op regions; the pass skips ops whose PARENT is an
        // interface op — wrap_into_async_regions.cpp:91-94).
        assert!(!ASYNC_LAYER_OPS.contains(&"DPUTask"));
        assert!(!ASYNC_LAYER_OPS.contains(&"PPETask"));
        assert!(!ASYNC_LAYER_OPS.contains(&"SwKernelRun"));
    }
}
