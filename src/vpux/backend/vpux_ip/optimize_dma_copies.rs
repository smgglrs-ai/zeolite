//! OptimizeDMACopies — translated 1:1
//! (dialect/VPUIP/transforms/passes/optimize_dma.cpp, 93 l + the
//! dma_optimization machinery under
//! src/dialect/VPUIP/utils/dma_optimization/: edge_model.cpp 457 l,
//! edge_collector.cpp 1044 l, copy_reuse_candidate_collection.cpp
//! 127 l, copy_reuse_approval_window.cpp 158 l,
//! copy_reuse_planner.cpp 100 l, edit_plan.cpp 58 l,
//! edit_plan_applier.cpp 36 l; the optimize-copies sub-pipeline
//! member at NPU40XX pipelines.cpp:97, boundary BT13).
//!
//! THE PATTERN (safeRunOnFunc :44-82): up to
//! getDefaultGreedyRewriteConfig().getMaxIterations() = 10 rounds
//! (utils/rewriter.cpp:428-434) of — (1) EdgeCollector::collect: the
//! read-only union-find grouping of Copy/SubView/ConcatView/view-like
//! "edge ops" into N-to-M Edges between compute/const/alloc/arg/return
//! boundaries; (2) CopyReusePlanner::planCopyReuse: FanOut copy-reuse
//! candidates, the CopyReuseApprovalWindow's guards, an EditPlan; (3)
//! EditPlanApplier: all replaceAllUsesWith first, then the erases
//! (dead copies, their private output-buffer allocs, the dead input
//! views), with AliasesInfo re-derived every round
//! (getAnalysisManager().invalidate({}) :76).
//!
//! THE APPROVAL GATE (copy_reuse_approval_window.cpp:108-118
//! checkWeightTableGuards — the ONLY destination-legality form): a
//! reuse is approved ONLY when every candidate copy is single-use,
//! DDR→CMX_NN, feeds a zero-offset NCEClusterTask WEIGHT TABLE
//! (getIsZeroOffsetWeightsTable + the operand IS the weight_table
//! slot), and its input view chain roots at a Const::DeclareOp.
//! THE LLM ARBITER (the reference's own member dumps):
//! the DeepSeek graph entering BT13 carries 113 weight_table operands
//! but ZERO is_zero_offset_weights_table unit props (the AVEPOOL/CONV
//! NCEClusterTasks of the LLM never stamp it) — the approval gate
//! cannot fire, and the reference's own member delta at BT13 is a
//! NO-OP (census before == after, see docs/vpux-dsgolden.md (j.38)).
//! The corpus (mnist/gqa/zdec) byte gates arbitrate the no-op there.
//!
//! SCOPE (the judgment call, recorded): LoopRegionBuilder
//! (loop_region_builder.cpp, 723 l) is NOT exercised by this pass —
//! EdgeCollector::collect's ONLY call site (optimize_dma.cpp:49)
//! passes the default-constructed (empty) LoopRegionBoundaryInfo, so
//! every loop-region lookup in the resolver resolves over empty maps
//! (default LoopRegionInfo, isValid() == false). The LoopRegionInfo
//! MODEL (loop_region.hpp:41-79) is translated in full; the builder
//! lands when a pass that constructs non-empty boundaries is
//! translated. The DistributedCast arm of classifyOp:152-157 is kept
//! (the name match) — no VPUIP.DistributedCast value exists on this
//! substrate (the 1-tile oracle; the LLM dumps carry zero).

use crate::vpux::core::aliases_info::AliasesInfo;
use crate::vpux::ir::{IrContext, MemoryKind, NdType, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};
use std::collections::{HashMap, HashSet};

const PASS: &str = "VPUIP.OptimizeDMACopies";

/// utils/rewriter.cpp:428-434 —
/// getDefaultGreedyRewriteConfig().getMaxIterations().
const MAX_ITERATIONS: i64 = 10;

//
// loop_region.hpp:18-38 — LoopRegion{kind, loopIndex} and the
// LoopRegionInfo extension (:55-79). The Tiling tileCoordinateAttr
// payload is never constructed on this substrate (see the module doc:
// the boundary maps are empty at this pass's only collect() call
// site), so the structured-tile identity reduces to the kind check.
//
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LoopRegionKind {
    #[default]
    None,
    Tiling,
    Vf,
}

/// loop_region.hpp:44-50 LoopRegionPortKind.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LoopRegionPortKind {
    #[default]
    Input,
    Output,
    DestBuffer,
}

/// loop_region.hpp:55-79 LoopRegionInfo (:61-63 TileCoordinateAttr
/// omitted — never constructed here; the model's methods translated).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct LoopRegionInfo {
    pub kind: LoopRegionKind,
    pub loop_index: i64,
    /// VF tile identity (:66); -1 = unset.
    pub tile_index: i64,
    pub port_kind: LoopRegionPortKind,
    pub port_idx: u32,
    pub has_port: bool,
}

impl LoopRegionInfo {
    /// loop_region.hpp:68-70 isValid.
    pub fn is_valid(&self) -> bool {
        self.kind != LoopRegionKind::None && self.loop_index >= 0
    }

    /// loop_region.hpp:72-77 hasTileIdentity (the Tiling arm reduces
    /// to "a tile coordinate was attached" — never on this substrate).
    pub fn has_tile_identity(&self) -> bool {
        match self.kind {
            LoopRegionKind::Tiling => false,
            LoopRegionKind::Vf => self.tile_index >= 0,
            LoopRegionKind::None => false,
        }
    }

    /// loop_region.hpp:79-81 hasSameRegionIdentity.
    pub fn has_same_region_identity(&self, other: &LoopRegionInfo) -> bool {
        self.kind == other.kind && self.loop_index == other.loop_index
    }

    /// loop_region.hpp:83-95 hasSameTileIdentity.
    pub fn has_same_tile_identity(&self, other: &LoopRegionInfo) -> bool {
        if self.kind != other.kind {
            return false;
        }
        match self.kind {
            LoopRegionKind::Tiling => false,
            LoopRegionKind::Vf => self.tile_index == other.tile_index,
            LoopRegionKind::None => true,
        }
    }
}

//
// edge_model.hpp:47-77 EdgeBoundary (+ edge_model.cpp:319-377 ctors).
//
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BoundaryKind {
    #[default]
    None,
    ComputeOp,
    FuncArg,
    Constant,
    AllocBuffer,
    FuncReturn,
    LoopRegion,
}

#[derive(Clone, Debug, Default)]
pub struct EdgeBoundary {
    /// edge_model.hpp:58 kind.
    pub kind: BoundaryKind,
    /// ComputeOp / Constant / AllocBuffer / FuncReturn payload
    /// (:60 op — Option: our None is the C++ nullptr).
    pub op: Option<OpId>,
    /// FuncArg payload — the block-argument value (:61 arg).
    pub arg: Option<ValueId>,
    /// :63 resultIdx for multi-result compute sources.
    pub result_idx: u32,
    /// :65 operandIdx for multi-operand compute and func.return targets.
    pub operand_idx: u32,
    /// :67 loopRegionInfo.
    pub loop_region_info: LoopRegionInfo,
}

impl EdgeBoundary {
    /// edge_model.cpp:324-326 none.
    pub fn none() -> EdgeBoundary {
        EdgeBoundary::default()
    }

    /// edge_model.cpp:328-333 compute.
    pub fn compute(op: OpId) -> EdgeBoundary {
        EdgeBoundary {
            kind: BoundaryKind::ComputeOp,
            op: Some(op),
            ..Default::default()
        }
    }

    /// edge_model.cpp:335-340 computeResult.
    pub fn compute_result(op: OpId, result_idx: u32) -> EdgeBoundary {
        EdgeBoundary {
            result_idx,
            ..EdgeBoundary::compute(op)
        }
    }

    /// edge_model.cpp:342-347 computeOperand.
    pub fn compute_operand(op: OpId, operand_idx: u32) -> EdgeBoundary {
        EdgeBoundary {
            operand_idx,
            ..EdgeBoundary::compute(op)
        }
    }

    /// edge_model.cpp:349-355 funcArg.
    pub fn func_arg(arg: ValueId) -> EdgeBoundary {
        EdgeBoundary {
            kind: BoundaryKind::FuncArg,
            arg: Some(arg),
            ..Default::default()
        }
    }

    /// edge_model.cpp:357-363 constant.
    pub fn constant(op: OpId) -> EdgeBoundary {
        EdgeBoundary {
            kind: BoundaryKind::Constant,
            op: Some(op),
            ..Default::default()
        }
    }

    /// edge_model.cpp:365-371 allocBuffer.
    pub fn alloc_buffer(op: OpId) -> EdgeBoundary {
        EdgeBoundary {
            kind: BoundaryKind::AllocBuffer,
            op: Some(op),
            ..Default::default()
        }
    }

    /// edge_model.cpp:373-379 funcReturn.
    pub fn func_return(op: OpId, operand_idx: u32) -> EdgeBoundary {
        EdgeBoundary {
            kind: BoundaryKind::FuncReturn,
            op: Some(op),
            operand_idx,
            ..Default::default()
        }
    }
}

/// edge_model.hpp:81-84 InputViewChain — the immutable source + the
/// ordered view ops of an EdgeNode's first data input.
#[derive(Clone, Debug)]
pub struct InputViewChain {
    pub source: ValueId,
    pub views: Vec<OpId>,
}

/// edge_model.hpp:93-97 NodeDetails::Kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum NodeKind {
    #[default]
    Other,
    Copy,
    Slice,
    Concat,
    ViewOp,
}

/// edge_model.hpp:86-109 NodeDetails — the per-op snapshot.
#[derive(Clone, Debug, Default)]
pub struct NodeDetails {
    pub kind: NodeKind,
    pub original_op: Option<OpId>,
    pub input_type: Option<NdType>,
    pub output_type: Option<NdType>,
    /// :99 removed — set when this node has been optimized away.
    pub removed: bool,
    pub src_mem_space: Option<MemoryKind>,
    pub dst_mem_space: Option<MemoryKind>,
    /// :105 dstBuff — the Copy output-buffer operand.
    pub dst_buff: Option<ValueId>,
    /// :107 inputViewChain.
    pub input_view_chain: Option<InputViewChain>,
}

impl NodeDetails {
    /// edge_model.cpp:384-386 isCopy.
    pub fn is_copy(&self) -> bool {
        self.kind == NodeKind::Copy
    }

    /// edge_model.cpp:388-390 isViewOp.
    pub fn is_view_op(&self) -> bool {
        self.kind == NodeKind::ViewOp
    }

    /// edge_model.cpp:392-394 isSlice.
    pub fn is_slice(&self) -> bool {
        self.kind == NodeKind::Slice
    }
}

/// The `areEquivalentViewOps` lambda (edge_model.cpp:404-411) —
/// operation equivalence ignoring operand/result VALUES and
/// locations: same op name, both single-operand single-result, no
/// regions, equal attribute dictionaries. The context is threaded
/// explicitly (the C++ comparator is a free lambda over
/// mlir::Operation*).
fn are_equivalent_view_ops(ctx: &IrContext, a: OpId, b: OpId) -> bool {
    let (da, db) = (ctx.op(a), ctx.op(b));
    da.name == db.name
        && da.operands.len() == 1
        && db.operands.len() == 1
        && da.results.len() == 1
        && db.results.len() == 1
        && da.regions.is_empty()
        && db.regions.is_empty()
        && da.attrs == db.attrs
}

/// edge_model.hpp:113-118 EdgeType.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum EdgeType {
    #[default]
    Normal,
    FanOut,
    FanIn,
    Many2Many,
}

/// edge_model.cpp:206-217 inferEdgeTypeFromBoundaryCounts.
pub fn infer_edge_type_from_boundary_counts(source_count: usize, target_count: usize) -> EdgeType {
    if source_count == 1 && target_count == 1 {
        EdgeType::Normal
    } else if source_count == 1 && target_count >= 2 {
        EdgeType::FanOut
    } else if source_count >= 2 && target_count == 1 {
        EdgeType::FanIn
    } else {
        EdgeType::Many2Many
    }
}

/// edge_model.hpp:121-137 EdgeNode — one op on the edge DAG; preds/
/// succs use the sentinel encoding (idx >= 0 -> nodes[idx]; idx < 0 ->
/// boundary slot ~idx).
#[derive(Clone, Debug)]
pub struct EdgeNode {
    pub op: Option<OpId>,
    pub preds: Vec<i32>,
    pub succs: Vec<i32>,
    pub details: NodeDetails,
    pub loop_region_info: LoopRegionInfo,
}

/// edge_model.hpp:140-166 Edge.
#[derive(Clone, Debug, Default)]
pub struct Edge {
    pub type_: EdgeType,
    pub sources: Vec<EdgeBoundary>,
    pub targets: Vec<EdgeBoundary>,
    pub nodes: Vec<EdgeNode>,
    pub source_entry_nodes: Vec<i32>,
    pub target_exit_nodes: Vec<i32>,
    pub loop_region_infos: Vec<LoopRegionInfo>,
}

impl Edge {
    /// edge_model.cpp:422-430 the is* family.
    pub fn is_normal(&self) -> bool {
        self.type_ == EdgeType::Normal
    }
    pub fn is_fan_in(&self) -> bool {
        self.type_ == EdgeType::FanIn
    }
    pub fn is_fan_out(&self) -> bool {
        self.type_ == EdgeType::FanOut
    }
    pub fn is_many2many(&self) -> bool {
        self.type_ == EdgeType::Many2Many
    }
    /// edge_model.cpp:434-436 isLoopRegion.
    pub fn is_loop_region(&self) -> bool {
        !self.loop_region_infos.is_empty()
    }

    /// edge_model.cpp:438-446 hasConcatNode.
    pub fn has_concat_node(&self) -> bool {
        self.nodes
            .iter()
            .any(|n| n.details.kind == NodeKind::Concat)
    }

    /// edge_model.cpp:400-449 validate — the boundary-kind, sentinel-
    /// range, symmetry, touch-node and type-consistency checks (the
    /// debug/validation surface; exercised by the unit tests).
    pub fn validate(&self) -> bool {
        let node_count = self.nodes.len() as i32;
        let source_count = self.sources.len() as i32;
        let target_count = self.targets.len() as i32;

        // validateEdgeBoundaries :79-117
        if self.sources.is_empty() || self.targets.is_empty() {
            return false;
        }
        let is_producer_kind = |k: BoundaryKind| {
            matches!(
                k,
                BoundaryKind::ComputeOp
                    | BoundaryKind::Constant
                    | BoundaryKind::AllocBuffer
                    | BoundaryKind::FuncArg
                    | BoundaryKind::LoopRegion
            )
        };
        let is_consumer_kind = |k: BoundaryKind| {
            matches!(
                k,
                BoundaryKind::ComputeOp | BoundaryKind::FuncReturn | BoundaryKind::LoopRegion
            )
        };
        if !self.sources.iter().all(|s| is_producer_kind(s.kind)) {
            return false;
        }
        if !self.targets.iter().all(|t| is_consumer_kind(t.kind)) {
            return false;
        }
        for s in &self.sources {
            if s.kind == BoundaryKind::LoopRegion
                && (!s.loop_region_info.is_valid() || !s.loop_region_info.has_port)
            {
                return false;
            }
        }
        for t in &self.targets {
            if t.kind == BoundaryKind::LoopRegion
                && (!t.loop_region_info.is_valid() || !t.loop_region_info.has_port)
            {
                return false;
            }
        }

        // validateNodeLink :152-171 over preds/succs
        let has_link = |links: &[i32], link: i32| links.contains(&link);
        let check = |links: &[i32], boundary_count: i32| -> bool {
            links.iter().all(|&link| {
                if link >= 0 {
                    link < node_count
                } else {
                    let boundary_index = !link;
                    boundary_index >= 0 && boundary_index < boundary_count
                }
            })
        };
        if !self.nodes.iter().all(|n| n.op.is_some()) {
            return false;
        }
        if !self.nodes.iter().all(|n| check(&n.preds, source_count)) {
            return false;
        }
        if !self.nodes.iter().all(|n| check(&n.succs, target_count)) {
            return false;
        }

        // validateNodeLinkSymmetry :186-213
        for (node_index, node) in self.nodes.iter().enumerate() {
            let node_index = node_index as i32;
            for &succ in &node.succs {
                if succ >= 0
                    && succ < node_count
                    && !has_link(&self.nodes[succ as usize].preds, node_index)
                {
                    return false;
                }
            }
            for &pred in &node.preds {
                if pred >= 0
                    && pred < node_count
                    && !has_link(&self.nodes[pred as usize].succs, node_index)
                {
                    return false;
                }
            }
        }

        // validateBoundaryTouchNodes :173-184
        let touch_nodes_ok = |touch: &[i32], expected: usize| -> bool {
            if !touch.is_empty() && touch.len() != expected {
                return false;
            }
            touch.iter().all(|&n| n >= -1 && n < node_count)
        };
        if !touch_nodes_ok(&self.source_entry_nodes, self.sources.len()) {
            return false;
        }
        if !touch_nodes_ok(&self.target_exit_nodes, self.targets.len()) {
            return false;
        }

        // validateBoundaryTouchConsistency :215-248
        let touch_consistency = |touch: &[i32], is_source: bool| -> bool {
            if touch.is_empty() {
                return true;
            }
            for (boundary_index, &touch_node_index) in touch.iter().enumerate() {
                let boundary_link = !(boundary_index as i32);
                let touches = |n: &EdgeNode| {
                    has_link(if is_source { &n.preds } else { &n.succs }, boundary_link)
                };
                if touch_node_index == -1 {
                    if self.nodes.iter().any(touches) {
                        return false;
                    }
                } else if !touches(&self.nodes[touch_node_index as usize]) {
                    return false;
                }
            }
            true
        };
        if !touch_consistency(&self.source_entry_nodes, true) {
            return false;
        }
        if !touch_consistency(&self.target_exit_nodes, false) {
            return false;
        }

        // validateEdgeType :119-136
        if self.sources.is_empty() || self.targets.is_empty() {
            return false;
        }
        self.type_ == infer_edge_type_from_boundary_counts(self.sources.len(), self.targets.len())
    }
}

/// edge_model.hpp:169-172 EdgeCollection.
#[derive(Clone, Debug, Default)]
pub struct EdgeCollection {
    pub edges: Vec<Edge>,
}

//
// edge_collector.cpp:60-98 — op classification.
//
/// edge_collector.cpp:69 OpTrait::Role.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Role {
    #[default]
    Unknown,
    Boundary,
    Transparent,
    Junction,
}

/// edge_collector.cpp:66-69 OpTrait.
#[derive(Clone, Copy, Debug, Default)]
struct OpTrait {
    role: Role,
    boundary_kind: BoundaryKind,
}

/// The classifyOp compute-boundary set (edge_collector.cpp:139-143):
/// the NCE cluster task, the software kernel, the placeholder stub,
/// and the DMA ops carrying edge data flow. VPUIP_TaskOp class
/// (ops.td:44-60) — Gather/Convert/Expand/PerAxisTile/Upsampling/
/// SpaceToDepth/DepthToSpace/Permute DMA.
fn is_compute_boundary_name(name: &OpName) -> bool {
    name.dialect == "VPUIP"
        && matches!(
            name.op.as_str(),
            "NCEClusterTask"
                | "SW.Kernel"
                | "Stub"
                | "GatherDMA"
                | "ConvertDMA"
                | "ExpandDMA"
                | "PerAxisTileDMA"
                | "UpsamplingDMA"
                | "SpaceToDepthDMA"
                | "DepthToSpaceDMA"
                | "PermuteDMA"
        )
}

/// The ConstantLike universe on this substrate: the Const dialect's
/// declaration ops (const/ops.td:31 Const_DeclareOp, :386
/// Const_MultiDeclareOp — the registry's two ConstantLike trait
/// holders). StorageElementTable is classified Constant separately
/// (edge_collector.cpp:148).
fn is_constant_like_name(name: &OpName) -> bool {
    (name.dialect == "Const" && matches!(name.op.as_str(), "Declare" | "MultiDeclare"))
        || (name.dialect == "VPUIP" && name.op == "StorageElementTable")
}

/// utils/analysis.cpp:52-69 isBufAllocOp — zero operands, one
/// result, a buffer type, only the Allocate effect. On this
/// substrate the Allocate-effect buffer alloc is bufferization's
/// memref.alloc (the LLM census's 25k allocs; the VPURT.Alloc form
/// does not exist yet at BT13 — it is created by the later VPURT
/// phase).
fn is_buf_alloc_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    od.operands.is_empty()
        && od.results.len() == 1
        && od.name.dialect == "memref"
        && od.name.op == "alloc"
}

/// edge_collector.cpp:137-165 classifyOp.
fn classify_op(ctx: &IrContext, op: OpId) -> OpTrait {
    let od = ctx.op(op);
    if is_compute_boundary_name(&od.name) {
        return OpTrait {
            role: Role::Boundary,
            boundary_kind: BoundaryKind::ComputeOp,
        };
    }
    if is_constant_like_name(&od.name) {
        return OpTrait {
            role: Role::Boundary,
            boundary_kind: BoundaryKind::Constant,
        };
    }
    if is_buf_alloc_op(ctx, op) {
        return OpTrait {
            role: Role::Boundary,
            boundary_kind: BoundaryKind::AllocBuffer,
        };
    }
    if od.name.dialect == "VPUIP" && od.name.op == "ConcatView" {
        return OpTrait {
            role: Role::Junction,
            boundary_kind: BoundaryKind::None,
        };
    }
    if od.name.dialect == "VPUIP"
        && matches!(
            od.name.op.as_str(),
            "Copy"
                | "SubView"
                | "PermuteCast"
                | "ShapeCast"
                | "GenericReshape"
                | "QuantizeCast"
                | "DistributedCast"
        )
    {
        return OpTrait {
            role: Role::Transparent,
            boundary_kind: BoundaryKind::None,
        };
    }
    OpTrait::default()
}

/// edge_collector.hpp:52-54 isComputeOp.
#[allow(dead_code)]
fn is_compute_op(ctx: &IrContext, op: OpId) -> bool {
    let t = classify_op(ctx, op);
    t.role == Role::Boundary && t.boundary_kind == BoundaryKind::ComputeOp
}

/// edge_collector.hpp:56-58 isEdgeOp.
fn is_edge_op(ctx: &IrContext, op: OpId) -> bool {
    let t = classify_op(ctx, op);
    t.role == Role::Transparent || t.role == Role::Junction
}

/// edge_collector.cpp:601-607 isViewLikeOp — the pure view-likes
/// (SubView and ConcatView are excluded: structural boundaries).
fn is_view_like_op(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "VPUIP"
        && matches!(
            n.op.as_str(),
            "PermuteCast" | "ShapeCast" | "GenericReshape" | "QuantizeCast" | "DistributedCast"
        )
}

//
// edge_collector.cpp:171-229 — data-in operand classification.
//

/// ops_interfaces.cpp:37-45 getLastMemRefPosition — the count of
/// leading buffer-typed values. On this substrate every value is a
/// buffer-typed NdType (the VPUIP.Barrier values appear only after
/// the VPURT task phase, past BT13 — the reference dump at this
/// boundary carries zero), so the position is the full length.
fn last_memref_position(len: usize) -> usize {
    len
}

/// ops_interfaces.cpp:252-257 getLayerInOpOperands — the leading
/// (inNum - outNum) operands.
fn layer_in_operand_count(ctx: &IrContext, op: OpId) -> usize {
    let od = ctx.op(op);
    let in_num = last_memref_position(od.operands.len());
    let out_num = last_memref_position(od.results.len());
    in_num.saturating_sub(out_num)
}

/// ops_interfaces.cpp:259-265 getLayerOutOpOperands — the trailing
/// outNum operands.
fn is_layer_output_operand(ctx: &IrContext, op: OpId, operand_index: usize) -> bool {
    let od = ctx.op(op);
    let in_num = last_memref_position(od.operands.len());
    let out_num = last_memref_position(od.results.len());
    operand_index >= in_num - out_num && operand_index < in_num
}

/// edge_collector.cpp:167-171 isLayerDataInOperand.
fn is_layer_data_in_operand(ctx: &IrContext, op: OpId, operand_index: usize) -> bool {
    operand_index < layer_in_operand_count(ctx, op)
}

/// The NCE operand-frame segment offsets (AttrSizedOperandSegments
/// over the 27-slot .td order; input=0, weights=3, weight_table=5 —
/// the patch_weights_table slot map). Returns the (start, size) of
/// `slot`, or None when the attr is absent.
fn nce_segment(ctx: &IrContext, task: OpId, slot: usize) -> Option<(usize, usize)> {
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())?;
    let mut op_idx = 0usize;
    for (i, &sz) in seg.iter().enumerate() {
        if i == slot {
            return Some((op_idx, sz as usize));
        }
        op_idx += sz as usize;
    }
    None
}

/// edge_collector.cpp:178-190 isNCEDataInOperand — the input ∪
/// weights ∪ weight_table mutable operand ranges (E#227976 scope).
fn is_nce_data_in_operand(ctx: &IrContext, task: OpId, operand_index: usize) -> bool {
    for &slot in &[0usize, 3, 5] {
        if let Some((start, size)) = nce_segment(ctx, task, slot) {
            if operand_index >= start && operand_index < start + size {
                return true;
            }
        }
    }
    false
}

/// edge_collector.cpp:192-229 isDataInOperand.
fn is_data_in_operand(ctx: &IrContext, op: OpId, operand_index: usize) -> bool {
    let od = ctx.op(op);
    if operand_index >= od.operands.len() {
        return false;
    }
    // :197-199 — Copy reads only its input operand.
    if od.name.dialect == "VPUIP" && od.name.op == "Copy" {
        return operand_index == 0;
    }
    // :201-204 — SubView reads only its source buffer.
    if od.name.dialect == "VPUIP" && od.name.op == "SubView" {
        return operand_index == 0;
    }
    // :206-213 — ConcatView: inputs AND output_buff (the view source
    // of the result ties writers into the same FanIn edge).
    if od.name.dialect == "VPUIP" && od.name.op == "ConcatView" {
        return true;
    }
    // :215-218 — StubOp: all operands are read-side inputs.
    if od.name.dialect == "VPUIP" && od.name.op == "Stub" {
        return true;
    }
    if od.name.dialect == "VPUIP" && od.name.op == "NCEClusterTask" {
        return is_nce_data_in_operand(ctx, op, operand_index);
    }
    // :220-222 — LayerOpInterface ops (the VPUIP_TaskOp DMA class on
    // this substrate).
    if is_compute_boundary_name(&od.name) {
        return is_layer_data_in_operand(ctx, op, operand_index);
    }
    // :224-225 — pure view-like ops carry data through operand 0.
    operand_index == 0
}

/// edge_collector.cpp:231-244 isDataFlowResultUse.
fn is_data_flow_result_use(
    ctx: &IrContext,
    user: OpId,
    operand_index: usize,
    trait_: OpTrait,
) -> bool {
    if operand_index >= ctx.op(user).operands.len() {
        return false;
    }
    if ctx.op(user).name.dialect == "func" && ctx.op(user).name.op == "return" {
        return true;
    }
    if trait_.role == Role::Transparent
        || trait_.role == Role::Junction
        || (trait_.role == Role::Boundary && trait_.boundary_kind == BoundaryKind::ComputeOp)
    {
        return is_data_in_operand(ctx, user, operand_index);
    }
    false
}

/// edge_collector.cpp:246-256 isLayerOutputOperand.
fn is_layer_output_operand_gated(ctx: &IrContext, op: OpId, operand_index: usize) -> bool {
    // the LayerOpInterface gate — the VPUIP_TaskOp DMA class
    if !is_compute_boundary_name(&ctx.op(op).name) {
        return false;
    }
    is_layer_output_operand(ctx, op, operand_index)
}

//
// edge_collector.cpp:73-87 — the boundary identity key.
//
/// edge_collector.cpp:66-72 BoundaryKey (op, index) — Option<OpId> is
/// our nullptr.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct BoundaryKey {
    op: Option<OpId>,
    index: i32,
}

/// edge_collector.cpp:89-101 valueBoundaryKey.
fn value_boundary_key(ctx: &IrContext, value: ValueId) -> BoundaryKey {
    match ctx.values[value.0 as usize].def {
        crate::vpux::ir::ValueDef::BlockArg { block, index } => {
            let _ = block;
            BoundaryKey {
                op: None,
                index: index as i32,
            }
        }
        crate::vpux::ir::ValueDef::OpResult { op, index } => BoundaryKey {
            op: Some(op),
            index: index as i32,
        },
    }
}

/// edge_collector.cpp:104-106 ResolvedBoundary.
#[derive(Clone, Debug)]
struct ResolvedBoundary {
    key: BoundaryKey,
    boundary: EdgeBoundary,
}

//
// edge_collector.cpp:266-501 — the boundary resolver. The pass's
// only collect() call site passes the default LoopRegionBoundaryInfo
// (optimize_dma.cpp:49), so the loop-region maps are EMPTY and every
// attach resolves to the default (invalid) LoopRegionInfo — the
// lookups are translated over the empty maps (loop_region.hpp:106-131).
//
struct EdgeBoundaryResolver;

impl EdgeBoundaryResolver {
    fn new() -> EdgeBoundaryResolver {
        EdgeBoundaryResolver
    }

    /// edge_collector.cpp:455-501 resolveProducerBoundaries.
    fn resolve_producer_boundaries(
        &self,
        ctx: &IrContext,
        producer_value: ValueId,
    ) -> Vec<ResolvedBoundary> {
        let mut out = Vec::new();
        let Some(defining_op) = ctx.defining_op(producer_value) else {
            // :458-465 — a block argument is a FuncArg boundary.
            if let crate::vpux::ir::ValueDef::BlockArg { .. } =
                ctx.values[producer_value.0 as usize].def
            {
                let mut b = EdgeBoundary::func_arg(producer_value);
                b.loop_region_info = self.attach_from_value(b.loop_region_info);
                out.push(ResolvedBoundary {
                    key: value_boundary_key(ctx, producer_value),
                    boundary: b,
                });
            }
            return out;
        };

        let trait_ = classify_op(ctx, defining_op);
        match trait_.role {
            Role::Boundary => {
                let boundary = match trait_.boundary_kind {
                    BoundaryKind::ComputeOp => {
                        // :485-494 — keep the exact result index.
                        let result_idx = match ctx.values[producer_value.0 as usize].def {
                            crate::vpux::ir::ValueDef::OpResult { op, index }
                                if op == defining_op =>
                            {
                                index as u32
                            }
                            _ => 0,
                        };
                        EdgeBoundary::compute_result(defining_op, result_idx)
                    }
                    BoundaryKind::Constant => EdgeBoundary::constant(defining_op),
                    BoundaryKind::AllocBuffer => EdgeBoundary::alloc_buffer(defining_op),
                    _ => return out,
                };
                let mut boundary = boundary;
                boundary.loop_region_info = self.attach_from_value(boundary.loop_region_info);
                out.push(ResolvedBoundary {
                    key: value_boundary_key(ctx, producer_value),
                    boundary,
                });
                out
            }
            // :496-499 — transparent/junction producers are NOT
            // boundaries (they are in-edge nodes).
            Role::Transparent | Role::Junction | Role::Unknown => out,
        }
    }

    /// edge_collector.cpp:503-531 resolveConsumerBoundaries.
    fn resolve_consumer_boundaries(
        &self,
        ctx: &IrContext,
        target_op: OpId,
        operand_index: usize,
        target_trait: OpTrait,
    ) -> Vec<ResolvedBoundary> {
        let mut out = Vec::new();
        let od = ctx.op(target_op);
        if od.name.dialect == "func" && od.name.op == "return" {
            let mut b = EdgeBoundary::func_return(target_op, operand_index as u32);
            b.loop_region_info = self.attach_from_use(b.loop_region_info);
            out.push(ResolvedBoundary {
                key: BoundaryKey {
                    op: Some(target_op),
                    index: operand_index as i32,
                },
                boundary: b,
            });
            return out;
        }
        if operand_index >= od.operands.len() {
            return out;
        }
        if target_trait.role == Role::Boundary
            && target_trait.boundary_kind == BoundaryKind::ComputeOp
        {
            let mut b = EdgeBoundary::compute_operand(target_op, operand_index as u32);
            b.loop_region_info = self.attach_from_use(b.loop_region_info);
            out.push(ResolvedBoundary {
                key: BoundaryKey {
                    op: Some(target_op),
                    index: operand_index as i32,
                },
                boundary: b,
            });
            return out;
        }
        // :524-527 — transparent/junction targets are in-edge nodes.
        out
    }

    /// edge_collector.cpp:409-417 attachLoopRegionInfoFromValue —
    /// over the EMPTY boundary maps (resolveValueLoopRegionInfo
    /// :355-373 returns the default info: no valueToLoopRegions
    /// entry, no operation info).
    fn attach_from_value(&self, current: LoopRegionInfo) -> LoopRegionInfo {
        current
    }

    /// edge_collector.cpp:419-437 attachLoopRegionInfoFromUse —
    /// over the empty operand/value/op maps.
    fn attach_from_use(&self, current: LoopRegionInfo) -> LoopRegionInfo {
        current
    }
}

//
// edge_collector.cpp:614-628 buildNodeDetails.
//
fn build_node_details(ctx: &IrContext, op: OpId) -> NodeDetails {
    let mut details = NodeDetails {
        original_op: Some(op),
        ..Default::default()
    };
    let od = ctx.op(op);
    if !od.operands.is_empty() {
        details.input_type = Some(ctx.value(od.operands[0]).ty.clone());
        details.src_mem_space = Some(ctx.value(od.operands[0]).ty.mem_kind);
    }
    if !od.results.is_empty() {
        details.output_type = Some(ctx.value(od.results[0]).ty.clone());
        details.dst_mem_space = Some(ctx.value(od.results[0]).ty.mem_kind);
    }
    if od.name.dialect == "VPUIP" && od.name.op == "Copy" {
        details.kind = NodeKind::Copy;
        details.dst_buff = od.operands.get(1).copied();
    } else if od.name.dialect == "VPUIP" && od.name.op == "SubView" {
        details.kind = NodeKind::Slice;
    } else if od.name.dialect == "VPUIP" && od.name.op == "ConcatView" {
        details.kind = NodeKind::Concat;
    } else if is_view_like_op(ctx, op) {
        details.kind = NodeKind::ViewOp;
    } else {
        details.kind = NodeKind::Other;
    }
    details
}

//
// edge_collector.cpp:637-700 — the union-find and boundary-slot
// materialization helpers.
//
fn register_boundary(
    boundaries: &mut Vec<EdgeBoundary>,
    boundary_index_by_key: &mut HashMap<BoundaryKey, i32>,
    key: BoundaryKey,
    boundary: EdgeBoundary,
) -> i32 {
    if let Some(&idx) = boundary_index_by_key.get(&key) {
        return idx;
    }
    let idx = boundaries.len() as i32;
    boundaries.push(boundary);
    boundary_index_by_key.insert(key, idx);
    idx
}

/// edge_collector.cpp:668-681 fillBoundaryEntryNodes (returns the
/// filled vector — the C++ writes through the out-param).
fn fill_boundary_entry_nodes(edge: &Edge) -> Vec<i32> {
    let mut entry_nodes: Vec<i32> = vec![-1; edge.sources.len()];
    for (node_index, node) in edge.nodes.iter().enumerate() {
        for &link in &node.preds {
            if link >= 0 {
                continue;
            }
            let source_index = !link;
            if source_index >= 0
                && (source_index as usize) < entry_nodes.len()
                && entry_nodes[source_index as usize] == -1
            {
                entry_nodes[source_index as usize] = node_index as i32;
            }
        }
    }
    entry_nodes
}

/// edge_collector.cpp:683-696 fillBoundaryExitNodes.
fn fill_boundary_exit_nodes(edge: &Edge) -> Vec<i32> {
    let mut exit_nodes: Vec<i32> = vec![-1; edge.targets.len()];
    for (node_index, node) in edge.nodes.iter().enumerate() {
        for &link in &node.succs {
            if link >= 0 {
                continue;
            }
            let target_index = !link;
            if target_index >= 0 && (target_index as usize) < exit_nodes.len() {
                // NOTE the reference's plain assignment here (not the
                // first-match guard of fillBoundaryEntryNodes).
                exit_nodes[target_index as usize] = node_index as i32;
            }
        }
    }
    exit_nodes
}

/// edge_collector.cpp:698-704 appendUniqueLink.
fn append_unique_link(links: &mut Vec<i32>, link_set: &mut HashSet<i32>, link: i32) {
    if link_set.insert(link) {
        links.push(link);
    }
}

/// edge_collector.cpp:706-721 fillLoopRegionInfos — over the empty
/// boundary maps every LoopRegionInfo is default (isValid() false),
/// so nothing is appended; translated in full for the shape.
fn fill_loop_region_infos(edge: &mut Edge) {
    edge.loop_region_infos.clear();
    let mut infos: Vec<LoopRegionInfo> = Vec::new();
    let append_unique = |info: &LoopRegionInfo, out: &mut Vec<LoopRegionInfo>| {
        if info.is_valid() && !out.contains(info) {
            out.push(*info);
        }
    };
    for s in &edge.sources {
        append_unique(&s.loop_region_info, &mut infos);
    }
    for t in &edge.targets {
        append_unique(&t.loop_region_info, &mut infos);
    }
    for n in &edge.nodes {
        append_unique(&n.loop_region_info, &mut infos);
    }
    edge.loop_region_infos = infos;
}

/// edge_collector.cpp:723-760 fillInputViewChains — the per-node
/// source + view-chain snapshot the approval window compares.
fn fill_input_view_chains(edge: &mut Edge, ctx: &IrContext) {
    for node_index in 0..edge.nodes.len() {
        let (op, preds_len, details_kind_ok) = {
            let node = &edge.nodes[node_index];
            (
                node.op,
                node.preds.len(),
                node.details.is_copy() || node.details.is_slice() || node.details.is_view_op(),
            )
        };
        let Some(op) = op else { continue };
        if ctx.op(op).operands.is_empty() || preds_len != 1 || !details_kind_ok {
            continue;
        }

        let mut chain = InputViewChain {
            source: ctx.op(op).operands[0],
            views: Vec::new(),
        };
        let predecessor = edge.nodes[node_index].preds[0];
        if predecessor >= 0 {
            let predecessor_index = predecessor as usize;
            if predecessor_index >= edge.nodes.len() {
                continue;
            }
            let (predecessor_op, predecessor_chain_ok) = {
                let predecessor_node = &edge.nodes[predecessor_index];
                (
                    predecessor_node.op,
                    predecessor_node.details.input_view_chain.is_some(),
                )
            };
            let is_sub_view_or_view_like = predecessor_op
                .map(|p| {
                    ctx.op(p).name.dialect == "VPUIP" && ctx.op(p).name.op == "SubView"
                        || is_view_like_op(ctx, p)
                })
                .unwrap_or(false);
            if is_sub_view_or_view_like {
                let p = predecessor_op.unwrap();
                let pd = ctx.op(p);
                let shape_ok = pd.operands.len() == 1
                    && pd.results.len() == 1
                    && pd.results[0] == chain.source
                    && pd.regions.is_empty();
                if !shape_ok || !predecessor_chain_ok {
                    continue;
                }
                chain = edge.nodes[predecessor_index]
                    .details
                    .input_view_chain
                    .clone()
                    .unwrap();
                chain.views.push(p);
            }
        }
        edge.nodes[node_index].details.input_view_chain = Some(chain);
    }
}

//
// edge_collector.cpp:763-1031 EdgeCollector::collect.
//
pub struct EdgeCollector;

impl EdgeCollector {
    pub fn new() -> EdgeCollector {
        EdgeCollector
    }

    /// edge_collector.cpp:811-1031 collect — build the connected
    /// Edge DAGs. The C++ walk (mlir pre-order) is the substrate's
    /// walk_block; the DenseMap iteration in Step 1b is replaced by
    /// the insertion-ordered Vec (the component OUTCOME is
    /// order-independent: union-into-smaller-index makes each
    /// component's root the minimum member index, and Step 2 re-walks
    /// in IR order for the per-component op order).
    pub fn collect(&self, ctx: &IrContext, func_block: crate::vpux::ir::BlockId) -> EdgeCollection {
        let mut out = EdgeCollection::default();
        let mut edge_index_by_op: HashMap<OpId, i32> = HashMap::new();
        let mut edge_ops_in_order: Vec<OpId> = Vec::new();
        let mut component_parent: Vec<i32> = Vec::new();

        // the local closures over the union-find
        fn find_root(parent: &mut Vec<i32>, mut edge_index: i32) -> i32 {
            // edge_collector.cpp:637-645 findComponentRoot (with the
            // path-halving step)
            while parent[edge_index as usize] != edge_index {
                let p = parent[edge_index as usize];
                parent[edge_index as usize] = parent[p as usize];
                edge_index = parent[edge_index as usize];
            }
            edge_index
        }
        fn merge(parent: &mut Vec<i32>, lhs: i32, rhs: i32) {
            // edge_collector.cpp:647-660 mergeEdgeComponents — union
            // into the smaller index for determinism.
            let lhs_root = find_root(parent, lhs);
            let rhs_root = find_root(parent, rhs);
            if lhs_root == rhs_root {
                return;
            }
            if lhs_root < rhs_root {
                parent[rhs_root as usize] = lhs_root;
            } else {
                parent[lhs_root as usize] = rhs_root;
            }
        }

        let walk: Vec<OpId> = ctx.walk_block(func_block);
        let get_or_create = |ctx: &IrContext,
                             op: OpId,
                             edge_index_by_op: &mut HashMap<OpId, i32>,
                             edge_ops_in_order: &mut Vec<OpId>,
                             component_parent: &mut Vec<i32>|
         -> i32 {
            // edge_collector.cpp:662-672 getOrCreateEdgeIndex.
            if let Some(&idx) = edge_index_by_op.get(&op) {
                return idx;
            }
            let idx = component_parent.len() as i32;
            component_parent.push(idx);
            edge_index_by_op.insert(op, idx);
            edge_ops_in_order.push(op);
            let _ = ctx;
            idx
        };

        // Step 1 (:847-888): assign edge ids and union adjacent edge ops.
        for &op in &walk {
            if !is_edge_op(ctx, op) {
                continue;
            }
            let edge_index = get_or_create(
                ctx,
                op,
                &mut edge_index_by_op,
                &mut edge_ops_in_order,
                &mut component_parent,
            );
            let od = ctx.op(op);
            for operand_index in 0..od.operands.len() {
                if !is_data_in_operand(ctx, op, operand_index) {
                    continue;
                }
                let operand_value = od.operands[operand_index];
                if let Some(defining_op) = ctx.defining_op(operand_value) {
                    if is_edge_op(ctx, defining_op) {
                        let producer_edge_index = get_or_create(
                            ctx,
                            defining_op,
                            &mut edge_index_by_op,
                            &mut edge_ops_in_order,
                            &mut component_parent,
                        );
                        merge(&mut component_parent, edge_index, producer_edge_index);
                    }
                }
            }
            for &result_value in &od.results.clone() {
                for u in ctx.value(result_value).uses.clone() {
                    let user = u.op;
                    if is_edge_op(ctx, user) && is_data_in_operand(ctx, user, u.operand) {
                        let user_edge_index = get_or_create(
                            ctx,
                            user,
                            &mut edge_index_by_op,
                            &mut edge_ops_in_order,
                            &mut component_parent,
                        );
                        merge(&mut component_parent, edge_index, user_edge_index);
                    }
                }
            }
        }

        // Step 1b (:890-913): merge sibling edge ops reading the same
        // EXTERNAL (non-EdgeOp) source value.
        let mut first_edge_index_by_source_value: HashMap<ValueId, i32> = HashMap::new();
        for &op in &edge_ops_in_order {
            let &edge_index = edge_index_by_op.get(&op).unwrap();
            let od = ctx.op(op);
            for operand_index in 0..od.operands.len() {
                if !is_data_in_operand(ctx, op, operand_index) {
                    continue;
                }
                let operand_value = od.operands[operand_index];
                let defining_op = ctx.defining_op(operand_value);
                if defining_op.map(|d| is_edge_op(ctx, d)).unwrap_or(false) {
                    continue;
                }
                let root = find_root(&mut component_parent, edge_index);
                match first_edge_index_by_source_value.get(&operand_value) {
                    Some(&first) => merge(&mut component_parent, edge_index, first),
                    None => {
                        first_edge_index_by_source_value.insert(operand_value, root);
                    }
                }
            }
        }

        if edge_index_by_op.is_empty() {
            return out;
        }

        // Step 2 (:921-936): group by component root in IR walk order.
        let mut edge_ops_by_root: HashMap<i32, Vec<OpId>> = HashMap::new();
        let mut component_root_order: Vec<i32> = Vec::new();
        for &op in &walk {
            let Some(&edge_index) = edge_index_by_op.get(&op) else {
                continue;
            };
            let component_root = find_root(&mut component_parent, edge_index);
            let component_ops = edge_ops_by_root.entry(component_root).or_insert_with(|| {
                component_root_order.push(component_root);
                Vec::new()
            });
            component_ops.push(op);
        }

        // Step 3 (:939-1029): materialize one Edge per root.
        let boundary_resolver = EdgeBoundaryResolver::new();
        for &component_root in &component_root_order {
            let edge_ops = &edge_ops_by_root[&component_root];
            let mut edge = Edge::default();

            let mut local_node_index_by_op: HashMap<OpId, i32> = HashMap::new();
            for (edge_op_index, &op) in edge_ops.iter().enumerate() {
                local_node_index_by_op.insert(op, edge_op_index as i32);
            }

            let mut source_boundary_map: HashMap<BoundaryKey, i32> = HashMap::new();
            let mut target_boundary_map: HashMap<BoundaryKey, i32> = HashMap::new();

            // :953-960 — the node snapshots.
            for &op in edge_ops {
                let node = EdgeNode {
                    op: Some(op),
                    preds: Vec::new(),
                    succs: Vec::new(),
                    details: build_node_details(ctx, op),
                    // resolveEdgeNodeLoopRegionInfo over the empty maps
                    loop_region_info: LoopRegionInfo::default(),
                };
                edge.nodes.push(node);
            }

            // :962-1011 — the adjacency.
            for edge_op_index in 0..edge_ops.len() {
                let op = edge_ops[edge_op_index];
                let od = ctx.op(op);
                let mut pred_links: HashSet<i32> = HashSet::new();
                let mut succ_links: HashSet<i32> = HashSet::new();

                for operand_index in 0..od.operands.len() {
                    if !is_data_in_operand(ctx, op, operand_index) {
                        continue;
                    }
                    let operand_value = od.operands[operand_index];
                    let defining_op = ctx.defining_op(operand_value);
                    if let Some(defining_op) = defining_op {
                        if let Some(&local_index) = local_node_index_by_op.get(&defining_op) {
                            let node = &mut edge.nodes[edge_op_index];
                            append_unique_link(&mut node.preds, &mut pred_links, local_index);
                            continue;
                        }
                    }

                    for resolved in
                        boundary_resolver.resolve_producer_boundaries(ctx, operand_value)
                    {
                        if resolved.boundary.kind == BoundaryKind::None {
                            continue;
                        }
                        let source_boundary_index = register_boundary(
                            &mut edge.sources,
                            &mut source_boundary_map,
                            resolved.key,
                            resolved.boundary,
                        );
                        let node = &mut edge.nodes[edge_op_index];
                        append_unique_link(
                            &mut node.preds,
                            &mut pred_links,
                            !source_boundary_index,
                        );
                    }
                }

                for &result_value in &od.results.clone() {
                    for u in ctx.value(result_value).uses.clone() {
                        let user = u.op;
                        let target_operand_index = u.operand;
                        let user_trait = {
                            let un = &ctx.op(user).name;
                            if un.dialect == "func" && un.op == "return" {
                                OpTrait::default()
                            } else {
                                classify_op(ctx, user)
                            }
                        };
                        // isResultUseForCollection (:834-842)
                        let is_result_use =
                            is_data_flow_result_use(ctx, user, target_operand_index, user_trait)
                                || (user_trait.role == Role::Boundary
                                    && user_trait.boundary_kind == BoundaryKind::ComputeOp
                                    && is_layer_output_operand_gated(
                                        ctx,
                                        user,
                                        target_operand_index,
                                    ));
                        if !is_result_use {
                            continue;
                        }
                        if let Some(&local_index) = local_node_index_by_op.get(&user) {
                            let node = &mut edge.nodes[edge_op_index];
                            append_unique_link(&mut node.succs, &mut succ_links, local_index);
                            continue;
                        }

                        for resolved in boundary_resolver.resolve_consumer_boundaries(
                            ctx,
                            user,
                            target_operand_index,
                            user_trait,
                        ) {
                            if resolved.boundary.kind == BoundaryKind::None {
                                continue;
                            }
                            let target_boundary_index = register_boundary(
                                &mut edge.targets,
                                &mut target_boundary_map,
                                resolved.key,
                                resolved.boundary,
                            );
                            let node = &mut edge.nodes[edge_op_index];
                            append_unique_link(
                                &mut node.succs,
                                &mut succ_links,
                                !target_boundary_index,
                            );
                        }
                    }
                }
            }

            // :1013-1024 — drop incomplete components.
            if edge.sources.is_empty() || edge.targets.is_empty() {
                continue;
            }

            let entry_nodes = fill_boundary_entry_nodes(&edge);
            let exit_nodes = fill_boundary_exit_nodes(&edge);
            fill_input_view_chains(&mut edge, ctx);
            edge.type_ =
                infer_edge_type_from_boundary_counts(edge.sources.len(), edge.targets.len());
            fill_loop_region_infos(&mut edge);
            edge.source_entry_nodes = entry_nodes;
            edge.target_exit_nodes = exit_nodes;

            out.edges.push(edge);
        }

        out
    }
}

impl Default for EdgeCollector {
    fn default() -> Self {
        EdgeCollector::new()
    }
}

//
// copy_reuse_candidate_collection.cpp
//

/// copy_reuse_candidate_collection.cpp:30-41 getCopyReuseDirection —
/// only DDR → CMX_NN is supported (E-172833).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DmaDirectionType {
    DdrToCmx,
}

fn get_copy_reuse_direction(ctx: &IrContext, copy: OpId) -> Option<DmaDirectionType> {
    let od = ctx.op(copy);
    let source_type = &ctx.value(od.operands[0]).ty;
    let destination_type = &ctx.value(od.results[0]).ty;
    if source_type.mem_kind == destination_type.mem_kind {
        return None;
    }
    if source_type.mem_kind == MemoryKind::DDR && destination_type.mem_kind == MemoryKind::CMX_NN {
        return Some(DmaDirectionType::DdrToCmx);
    }
    None
}

/// copy_reuse_candidate_collection.hpp:29-36 CopyReuseCandidate.
#[derive(Clone, Debug)]
struct CopyReuseCandidate {
    copy: OpId,
    /// The compute operands reached from the copy result through the
    /// supported view chain — (op, operand_index) is our OpOperand*.
    consumer_operands: Vec<(OpId, usize)>,
    node_details: NodeDetails,
}

/// copy_reuse_candidate_collection.cpp:45-52 getTargetBoundary.
fn get_target_boundary<'a>(edge: &'a Edge, successor: i32) -> Option<&'a EdgeBoundary> {
    if successor >= 0 {
        return None;
    }
    let target_index = (!successor) as usize;
    if target_index < edge.targets.len() {
        Some(&edge.targets[target_index])
    } else {
        None
    }
}

/// copy_reuse_candidate_collection.cpp:54-62 getTargetOperand — the
/// (op, operand_idx) pair when the boundary's operand slot holds
/// `value`.
fn get_target_operand(
    ctx: &IrContext,
    value: ValueId,
    target: Option<&EdgeBoundary>,
) -> Option<(OpId, usize)> {
    let target = target?;
    let op = target.op?;
    let operand_idx = target.operand_idx as usize;
    let operands = &ctx.op(op).operands;
    if operand_idx >= operands.len() {
        return None;
    }
    (operands[operand_idx] == value).then_some((op, operand_idx))
}

/// copy_reuse_candidate_collection.cpp:64-71 buildCopyReuseCandidate.
fn build_copy_reuse_candidate(
    copy: OpId,
    consumer_operands: Vec<(OpId, usize)>,
    node: &EdgeNode,
) -> Option<CopyReuseCandidate> {
    if node.details.input_view_chain.is_none() || consumer_operands.is_empty() {
        return None;
    }
    Some(CopyReuseCandidate {
        copy,
        consumer_operands,
        node_details: node.details.clone(),
    })
}

/// copy_reuse_candidate_collection.cpp:73-104
/// buildDdrToCmxFanOutCandidate — walk each successor through the
/// view/slice chain to its compute boundary.
fn build_ddr_to_cmx_fan_out_candidate(
    ctx: &IrContext,
    copy: OpId,
    node_index: usize,
    edge: &Edge,
) -> Option<CopyReuseCandidate> {
    let node = &edge.nodes[node_index];
    let mut consumer_operands: Vec<(OpId, usize)> = Vec::new();

    for &successor in &node.succs {
        let mut value = ctx.op(copy).results[0];
        let mut successor = successor;
        // Shared buffer -> DDR2CMX -> viewOps -> computeOp
        while successor >= 0 {
            let successor_index = successor as usize;
            if successor_index >= edge.nodes.len() {
                return None;
            }
            let user_node = &edge.nodes[successor_index];
            let maybe_view_op = user_node.op?;
            if (!user_node.details.is_slice() && !user_node.details.is_view_op())
                || ctx.op(maybe_view_op).operands[0] != value
                || user_node.succs.len() != 1
            {
                return None;
            }
            value = ctx.op(maybe_view_op).results[0];
            successor = user_node.succs[0];
        }
        let target = get_target_boundary(edge, successor);
        let target_operand = get_target_operand(ctx, value, target);
        let target_operand = target_operand?;
        if target?.kind != BoundaryKind::ComputeOp {
            return None;
        }
        consumer_operands.push(target_operand);
    }
    build_copy_reuse_candidate(copy, consumer_operands, node)
}

/// copy_reuse_candidate_collection.cpp:106-123
/// appendFanOutLikeCopyCandidates.
fn append_fan_out_like_copy_candidates(
    ctx: &IrContext,
    edge: &Edge,
    candidates: &mut Vec<CopyReuseCandidate>,
) {
    if !edge.is_fan_out() {
        return;
    }
    for node_index in 0..edge.nodes.len() {
        let node = &edge.nodes[node_index];
        let Some(op) = node.op else { continue };
        let is_copy = {
            let n = &ctx.op(op).name;
            n.dialect == "VPUIP" && n.op == "Copy"
        };
        if !is_copy || node.succs.is_empty() {
            continue;
        }
        if get_copy_reuse_direction(ctx, op).is_none() {
            continue;
        }
        if let Some(candidate) = build_ddr_to_cmx_fan_out_candidate(ctx, op, node_index, edge) {
            candidates.push(candidate);
        }
    }
}

/// copy_reuse_candidate_collection.cpp:125-131
/// collectCopyReuseCandidates.
fn collect_copy_reuse_candidates(
    ctx: &IrContext,
    edge_collection: &EdgeCollection,
) -> Vec<CopyReuseCandidate> {
    let mut candidates = Vec::new();
    for edge in &edge_collection.edges {
        append_fan_out_like_copy_candidates(ctx, edge, &mut candidates);
    }
    candidates
}

//
// copy_reuse_approval_window.cpp
//

/// copy_reuse_approval_window.hpp:29-42 ApprovedCopyReuse.
#[derive(Clone, Debug)]
struct ApprovedCopyReuse {
    removed_copy: OpId,
    old_result: ValueId,
    new_result: ValueId,
    dead_output_buffer_owner: Option<OpId>,
    removed_copy_input_views: Vec<OpId>,
}

/// copy_reuse_approval_window.cpp:40-46 areCopyTransfersCompatible.
fn are_copy_transfers_compatible(
    ctx: &IrContext,
    kept_copy: &CopyReuseCandidate,
    sibling: &CopyReuseCandidate,
) -> bool {
    if ctx.value(ctx.op(kept_copy.copy).results[0]).ty
        != ctx.value(ctx.op(sibling.copy).results[0]).ty
    {
        return false;
    }
    kept_copy
        .node_details
        .has_equivalent_input_view_chain_ctx(ctx, &sibling.node_details)
}

/// copy_reuse_approval_window.cpp:51-65 checkWeightTableGuards —
/// every candidate a single-use copy feeding a zero-offset weight
/// table.
fn check_weight_table_guards(ctx: &IrContext, candidates: &[&CopyReuseCandidate]) -> bool {
    candidates.iter().all(|candidate| {
        if candidate.consumer_operands.len() != 1 {
            return false;
        }
        let Some(chain) = &candidate.node_details.input_view_chain else {
            return false;
        };
        let source_defines_const = ctx
            .defining_op(chain.source)
            .map(|d| {
                let n = &ctx.op(d).name;
                n.dialect == "Const" && n.op == "Declare"
            })
            .unwrap_or(false);
        if !source_defines_const {
            return false;
        }
        let (consumer_op, operand_idx) = candidate.consumer_operands[0];
        let n = &ctx.op(consumer_op).name;
        if !(n.dialect == "VPUIP" && n.op == "NCEClusterTask") {
            return false;
        }
        // getIsZeroOffsetWeightsTable (UnitProp) + the operand IS the
        // weight_table slot + the copy result has exactly one use.
        let zero_offset = ctx
            .get_attr(consumer_op, "is_zero_offset_weights_table")
            .is_some();
        let copy_result = ctx.op(candidate.copy).results[0];
        let has_one_use = ctx.value(copy_result).uses.len() == 1;
        let weight_table = nce_segment(ctx, consumer_op, 5)
            .and_then(|(start, size)| (size == 1).then(|| ctx.op(consumer_op).operands[start]));
        zero_offset
            && has_one_use
            && ctx.op(consumer_op).operands[operand_idx] == copy_result
            && weight_table == Some(copy_result)
    })
}

/// copy_reuse_approval_window.cpp:75-77
/// checkCopyReuseDestinationLegality.
fn check_copy_reuse_destination_legality(
    ctx: &IrContext,
    candidates: &[&CopyReuseCandidate],
) -> bool {
    check_weight_table_guards(ctx, candidates)
}

/// copy_reuse_approval_window.cpp:82-109
/// getErasableSiblingCopyOutputBufferOwner.
fn get_erasable_sibling_copy_output_buffer_owner(
    ctx: &IrContext,
    aliases_info: &AliasesInfo,
    sibling: &CopyReuseCandidate,
) -> Option<OpId> {
    let sibling_output_buffer = ctx.op(sibling.copy).operands[1];
    // not a block argument, exactly one use
    if matches!(
        ctx.values[sibling_output_buffer.0 as usize].def,
        crate::vpux::ir::ValueDef::BlockArg { .. }
    ) {
        return None;
    }
    let uses = &ctx.value(sibling_output_buffer).uses;
    if uses.len() != 1 {
        return None;
    }
    let only_use = &uses[0];
    // CopyOp operand 1 is the output buffer.
    if only_use.op != sibling.copy || only_use.operand != 1 {
        return None;
    }
    let output_buffer_defining_op = ctx.defining_op(sibling_output_buffer)?;
    if ctx.op(output_buffer_defining_op).results.len() != 1 {
        return None;
    }
    // no multiple roots or aliases
    let roots = aliases_info.get_roots(sibling_output_buffer);
    if roots.len() != 1 || roots[0] != sibling_output_buffer {
        return None;
    }
    let sibling_result = ctx.op(sibling.copy).results[0];
    if aliases_info
        .get_all_aliases(sibling_output_buffer)
        .iter()
        .any(|&alias| alias != sibling_output_buffer && alias != sibling_result)
    {
        return None;
    }
    Some(output_buffer_defining_op)
}

/// copy_reuse_approval_window.cpp:130-176
/// CopyReuseApprovalWindow::approve.
fn approve(
    ctx: &IrContext,
    aliases_info: &AliasesInfo,
    candidates: &[CopyReuseCandidate],
) -> Vec<ApprovedCopyReuse> {
    let mut approved_reuses: Vec<ApprovedCopyReuse> = Vec::new();
    let mut approved_copy_ops: HashSet<OpId> = HashSet::new();

    for kept_copy_index in 0..candidates.len() {
        let kept_candidate = &candidates[kept_copy_index];
        if approved_copy_ops.contains(&kept_candidate.copy) {
            continue;
        }
        let Some(direction) = get_copy_reuse_direction(ctx, kept_candidate.copy) else {
            continue;
        };
        // transfer compatibility
        let mut compatible_copies: Vec<&CopyReuseCandidate> = vec![kept_candidate];
        for candidate in candidates.iter().skip(kept_copy_index + 1) {
            if approved_copy_ops.contains(&candidate.copy)
                || get_copy_reuse_direction(ctx, candidate.copy) != Some(direction)
                || !are_copy_transfers_compatible(ctx, kept_candidate, candidate)
            {
                continue;
            }
            compatible_copies.push(candidate);
        }
        if compatible_copies.len() < 2 {
            continue;
        }

        if !check_copy_reuse_destination_legality(ctx, &compatible_copies) {
            continue;
        }

        let mut approved_copy_reuse: Vec<ApprovedCopyReuse> = Vec::new();
        let kept_copy = compatible_copies[0];
        let mut all_sibling_output_buffers_can_be_removed = true;
        for sibling in compatible_copies.iter().skip(1) {
            let Some(dead_output_buffer_defining_op) =
                get_erasable_sibling_copy_output_buffer_owner(ctx, aliases_info, sibling)
            else {
                all_sibling_output_buffers_can_be_removed = false;
                break;
            };
            approved_copy_reuse.push(ApprovedCopyReuse {
                removed_copy: sibling.copy,
                old_result: ctx.op(sibling.copy).results[0],
                new_result: ctx.op(kept_copy.copy).results[0],
                dead_output_buffer_owner: Some(dead_output_buffer_defining_op),
                removed_copy_input_views: sibling
                    .node_details
                    .input_view_chain
                    .as_ref()
                    .map(|c| c.views.clone())
                    .unwrap_or_default(),
            });
        }
        if !all_sibling_output_buffers_can_be_removed {
            continue;
        }

        approved_reuses.append(&mut approved_copy_reuse);
        for candidate in &compatible_copies {
            approved_copy_ops.insert(candidate.copy);
        }
    }

    approved_reuses
}

//
// copy_reuse_planner.cpp
//

/// copy_reuse_planner.cpp:32-66 collectDeadInputViews — the dead
/// view fixpoint + the leaf-first erase order. The C++
/// SmallPtrSet iteration order only affects the erase ORDER (never
/// the set); the substrate iterates insertion order — erasures
/// never reorder surviving ops, so the emitted bytes are identical.
fn collect_dead_input_views(ctx: &IrContext, approved_reuses: &[ApprovedCopyReuse]) -> Vec<OpId> {
    let mut removed_copies: HashSet<OpId> = HashSet::new();
    let mut candidate_views: Vec<OpId> = Vec::new();
    let mut candidate_view_set: HashSet<OpId> = HashSet::new();
    for approval in approved_reuses {
        removed_copies.insert(approval.removed_copy);
        for &view in &approval.removed_copy_input_views {
            if candidate_view_set.insert(view) {
                candidate_views.push(view);
            }
        }
    }

    let mut dead_views: HashSet<OpId> = HashSet::new();
    let mut dead_view_order: Vec<OpId> = Vec::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &view in &candidate_views {
            if dead_views.contains(&view) || ctx.op(view).results.len() != 1 {
                continue;
            }
            let result = ctx.op(view).results[0];
            let all_dead = ctx
                .value(result)
                .uses
                .iter()
                .all(|u| removed_copies.contains(&u.op) || dead_views.contains(&u.op));
            if all_dead {
                dead_views.insert(view);
                dead_view_order.push(view);
                changed = true;
            }
        }
    }

    // the leaf-first erase order (:60-66): repeatedly take a dead
    // view with no dead-view user.
    let mut erase_order: Vec<OpId> = Vec::new();
    let mut remaining: Vec<OpId> = dead_view_order;
    while !remaining.is_empty() {
        let leaf_position = remaining.iter().position(|&view| {
            let result = ctx.op(view).results[0];
            !ctx.value(result)
                .uses
                .iter()
                .any(|u| remaining.contains(&u.op))
        });
        let Some(leaf_position) = leaf_position else {
            return Vec::new();
        };
        erase_order.push(remaining.remove(leaf_position));
    }
    erase_order
}

/// copy_reuse_planner.cpp:68-81 emitApprovedReuses.
fn emit_approved_reuses(
    ctx: &IrContext,
    approved_reuses: &[ApprovedCopyReuse],
    out: &mut EditPlan,
) {
    for approval in approved_reuses {
        out.replace_all_uses_with(approval.old_result, approval.new_result);
        out.erase_op(approval.removed_copy);
        if let Some(dead_output_buffer_owner) = approval.dead_output_buffer_owner {
            out.erase_op(dead_output_buffer_owner);
        }
    }
    for dead_view in collect_dead_input_views(ctx, approved_reuses) {
        out.erase_op(dead_view);
    }
}

/// copy_reuse_planner.cpp:83-99 CopyReusePlanner::planCopyReuse.
fn plan_copy_reuse(
    ctx: &IrContext,
    aliases_info: &AliasesInfo,
    edges: &EdgeCollection,
    out: &mut EditPlan,
) -> usize {
    // Step 1: candidates.
    let candidates = collect_copy_reuse_candidates(ctx, edges);
    if candidates.len() < 2 {
        return 0;
    }
    // Step 2: approval.
    let approved_reuses = approve(ctx, aliases_info, &candidates);
    if approved_reuses.is_empty() {
        return 0;
    }
    // Step 3: the edit plan.
    emit_approved_reuses(ctx, &approved_reuses, out);
    approved_reuses.len()
}

//
// edit_plan.cpp / edit_plan_applier.cpp
//

/// edit_plan.hpp:44-47 EditKind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EditKind {
    ReplaceAllUsesWith,
    EraseOp,
}

/// edit_plan.hpp:49-54 EditOp.
#[derive(Clone, Copy, Debug)]
struct EditOp {
    kind: EditKind,
    op: Option<OpId>,
    lhs_value: Option<ValueId>,
    rhs_value: Option<ValueId>,
}

/// edit_plan.hpp:56-91 EditPlan — replacements first, erases second
/// (the applier's contract).
#[derive(Default)]
pub struct EditPlan {
    ops: Vec<EditOp>,
    erased_set: HashSet<OpId>,
    replace_all_uses_sources: HashSet<ValueId>,
}

impl EditPlan {
    /// edit_plan.cpp:13-25 replaceAllUsesWith.
    pub fn replace_all_uses_with(&mut self, lhs: ValueId, rhs: ValueId) {
        if self.replace_all_uses_sources.contains(&lhs) {
            return;
        }
        self.ops.push(EditOp {
            kind: EditKind::ReplaceAllUsesWith,
            op: None,
            lhs_value: Some(lhs),
            rhs_value: Some(rhs),
        });
        self.replace_all_uses_sources.insert(lhs);
    }

    /// edit_plan.cpp:27-38 eraseOp.
    pub fn erase_op(&mut self, op: OpId) {
        if !self.erased_set.insert(op) {
            return;
        }
        self.ops.push(EditOp {
            kind: EditKind::EraseOp,
            op: Some(op),
            lhs_value: None,
            rhs_value: None,
        });
    }

    /// edit_plan.cpp:40-60 verify — no invalid or duplicate edits.
    pub fn verify(&self) -> bool {
        let mut replace_sources: HashSet<ValueId> = HashSet::new();
        let mut erased_ops: HashSet<OpId> = HashSet::new();
        for edit in &self.ops {
            match edit.kind {
                EditKind::ReplaceAllUsesWith => {
                    let (Some(lhs), Some(rhs)) = (edit.lhs_value, edit.rhs_value) else {
                        return false;
                    };
                    if lhs == rhs || !replace_sources.insert(lhs) {
                        return false;
                    }
                }
                EditKind::EraseOp => {
                    let Some(op) = edit.op else { return false };
                    if !erased_ops.insert(op) {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    pub fn size(&self) -> usize {
        self.ops.len()
    }
}

/// edit_plan_applier.cpp:16-37 EditPlanApplier::run — returns false
/// on verification failure (the caller logs and stops, mirroring
/// mlir::failed); the erase leg asserts use-empty (VPUX_THROW_UNLESS
/// :32-34) — surfaced as the failure return.
fn apply_edit_plan(ctx: &mut IrContext, plan: &EditPlan) -> bool {
    if !plan.verify() {
        return false;
    }

    for edit in &plan.ops {
        if edit.kind == EditKind::ReplaceAllUsesWith {
            let lhs = edit.lhs_value.unwrap();
            let rhs = edit.rhs_value.unwrap();
            ctx.replace_all_uses_with(lhs, rhs);
        }
    }

    for edit in &plan.ops {
        if edit.kind != EditKind::EraseOp {
            continue;
        }
        let op = edit.op.unwrap();
        // VPUX_THROW_UNLESS(edit.op->use_empty(), ...) — every
        // RESULT's use list must be empty before the erase.
        let use_empty = ctx
            .op(op)
            .results
            .iter()
            .all(|&r| ctx.value(r).uses.is_empty());
        if !use_empty {
            // the reference THROWS here — an op with remaining uses
            // cannot be erased; surfaced as the round-stopping failure
            return false;
        }
        ctx.erase_op(op);
    }

    true
}

//
// optimize_dma.cpp:29-82 — the pass.
//
pub struct OptimizeDmacopiesPass;

impl Pass for OptimizeDmacopiesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/optimize_dma.cpp (93 l) + \
         dialect/VPUIP/utils/dma_optimization/{edge_model,edge_collector,\
         copy_reuse_candidate_collection,copy_reuse_approval_window,\
         copy_reuse_planner,edit_plan,edit_plan_applier}.cpp (1946 l) — \
         the DMA copy-reuse planner (BT13)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // safeRunOnFunc :44-82 — up to maxRounds greedy rounds.
        let func_block = ctx.module_block();
        for round in 0..MAX_ITERATIONS {
            // ---- Step 1: collect edges.
            let collector = EdgeCollector::new();
            let edge_collection = collector.collect(ctx, func_block);
            if edge_collection.edges.is_empty() {
                break;
            }

            // ---- Step 2: plan copy reuse (AliasesInfo re-derived per
            // round — getAnalysisManager().invalidate({}) :76).
            let mut edit_plan = EditPlan::default();
            let aliases_info = AliasesInfo::new(ctx, func_block);
            let _planned = plan_copy_reuse(ctx, &aliases_info, &edge_collection, &mut edit_plan);

            if edit_plan.is_empty() {
                // :62-65 — fixpoint reached.
                break;
            }

            // ---- Step 3: apply.
            if !apply_edit_plan(ctx, &edit_plan) {
                // :70-73 — verification failed; abort applying.
                break;
            }
            let _ = round;
        }
        Ok(())
    }
}

impl NodeDetails {
    /// The context-threaded form of hasEquivalentInputViewChain (the
    /// C++ comparator is a free lambda; the substrate threads the
    /// shared &IrContext explicitly).
    pub fn has_equivalent_input_view_chain_ctx(
        &self,
        ctx: &IrContext,
        other: &NodeDetails,
    ) -> bool {
        let (Some(lhs), Some(rhs)) = (&self.input_view_chain, &other.input_view_chain) else {
            return false;
        };
        if lhs.source != rhs.source || lhs.views.len() != rhs.views.len() {
            return false;
        }
        lhs.views
            .iter()
            .zip(rhs.views.iter())
            .all(|(&a, &b)| are_equivalent_view_ops(ctx, a, b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, Shape};
    use crate::vpux::ir::Attribute;
    use crate::vpux::ir::{create_op_at, InsertPos};
    use crate::vpux::passes::PassContext;

    fn ty(shape: &[i64], mem: MemoryKind) -> NdType {
        NdType {
            bounds: None,
            order_explicit: false,
            shape: Shape(shape.to_vec()),
            order: DimsOrder::from_num_dims(4),
            elem_type: ElemType::F16,
            mem_kind: mem,
            strides: None,
            quant: None,
        }
    }

    fn add(
        ctx: &mut IrContext,
        name: (&str, &str),
        operands: Vec<ValueId>,
        results: Vec<NdType>,
    ) -> OpId {
        let mb = ctx.module_block();
        create_op_at(
            ctx,
            OpName::new(name.0, name.1),
            operands,
            results,
            None,
            InsertPos::BlockEnd(mb),
        )
    }

    /// ctx.op(op).results[0] — hoisted before the mutable `add` calls.
    fn res(ctx: &IrContext, op: OpId) -> ValueId {
        ctx.op(op).results[0]
    }

    /// The weights-table FanOut fixture: one Const::Declare source,
    /// two equivalent SubView chains, two DDR→CMX copies each feeding
    /// a zero-offset NCEClusterTask weight_table, private memref.alloc
    /// output buffers.
    #[test]
    fn fanout_weights_table_reuse_applies() {
        let mut ctx = IrContext::default();

        let cst = add(
            &mut ctx,
            ("Const", "Declare"),
            vec![],
            vec![ty(&[128, 1, 1, 4], MemoryKind::DDR)],
        );
        let mut subviews = Vec::new();
        for _ in 0..2 {
            let cst_res = res(&ctx, cst);
            let sv = add(
                &mut ctx,
                ("VPUIP", "SubView"),
                vec![cst_res],
                vec![ty(&[128, 1, 1, 4], MemoryKind::DDR)],
            );
            ctx.set_attr(sv, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
            ctx.set_attr(sv, "static_sizes", Attribute::IntArray(vec![128, 1, 1, 4]));
            subviews.push(sv);
        }

        let mut copies = Vec::new();
        let mut allocs = Vec::new();
        let mut nces = Vec::new();
        for sv in subviews.clone() {
            let out_buff = add(
                &mut ctx,
                ("memref", "alloc"),
                vec![],
                vec![ty(&[128, 1, 1, 4], MemoryKind::CMX_NN)],
            );
            let sv_res = res(&ctx, sv);
            let out_res = res(&ctx, out_buff);
            let copy = add(
                &mut ctx,
                ("VPUIP", "Copy"),
                vec![sv_res, out_res],
                vec![ty(&[128, 1, 1, 4], MemoryKind::CMX_NN)],
            );
            // the NCE's INPUT comes from its own activation buffer —
            // only the WEIGHT TABLE reads the copy result (the guard
            // requires exactly one consumer operand)
            let act = add(
                &mut ctx,
                ("memref", "alloc"),
                vec![],
                vec![ty(&[1, 16, 1, 128], MemoryKind::CMX_NN)],
            );
            let act_res = res(&ctx, act);
            let copy_res = res(&ctx, copy);
            let nce = add(
                &mut ctx,
                ("VPUIP", "NCEClusterTask"),
                // input, weight_table (segment sizes [1,0,0,0,0,1,...])
                vec![act_res, copy_res],
                vec![ty(&[1, 16, 1, 128], MemoryKind::CMX_NN)],
            );
            ctx.set_attr(
                nce,
                "operandSegmentSizes",
                Attribute::IntArray(vec![
                    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ]),
            );
            ctx.set_attr(nce, "is_zero_offset_weights_table", Attribute::Unit);
            copies.push(copy);
            allocs.push(out_buff);
            nces.push(nce);
        }

        let mut pass = OptimizeDmacopiesPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        // the sibling copy + its private alloc + its dead SubView are
        // erased; the kept chain survives; the sibling NCE's
        // weight_table now reads the KEPT copy's result
        let (kept, removed) = (copies[0], copies[1]);
        let (kept_sv, removed_sv) = (subviews[0], subviews[1]);
        assert!(
            ctx.op(removed).block.is_none(),
            "the sibling copy is erased"
        );
        assert!(
            ctx.op(allocs[1]).block.is_none(),
            "the private alloc is erased"
        );
        assert!(
            ctx.op(removed_sv).block.is_none(),
            "the dead input view is erased"
        );
        assert!(ctx.op(kept).block.is_some(), "the kept copy survives");
        assert!(ctx.op(kept_sv).block.is_some(), "the kept view survives");
        assert!(ctx.op(nces[1]).block.is_some());
        let kept_result = ctx.op(kept).results[0];
        // the sibling NCE's WEIGHT TABLE slot now reads the KEPT
        // copy's result (its input slot keeps its own activation)
        let weight_table = nce_segment(&ctx, nces[1], 5)
            .map(|(start, size)| (size == 1).then(|| ctx.op(nces[1]).operands[start]))
            .flatten();
        assert_eq!(weight_table, Some(kept_result));
    }

    /// checkWeightTableGuards decline: no is_zero_offset_weights_table
    /// → zero edits (the LLM's own shape — the no-op proof class).
    #[test]
    fn no_zero_offset_prop_is_a_noop() {
        let mut ctx = IrContext::default();
        let cst = add(
            &mut ctx,
            ("Const", "Declare"),
            vec![],
            vec![ty(&[128, 1, 1, 4], MemoryKind::DDR)],
        );
        let mut copies = Vec::new();
        for _ in 0..2 {
            let cst_res = res(&ctx, cst);
            let sv = add(
                &mut ctx,
                ("VPUIP", "SubView"),
                vec![cst_res],
                vec![ty(&[128, 1, 1, 4], MemoryKind::DDR)],
            );
            ctx.set_attr(sv, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
            ctx.set_attr(sv, "static_sizes", Attribute::IntArray(vec![128, 1, 1, 4]));
            let out_buff = add(
                &mut ctx,
                ("memref", "alloc"),
                vec![],
                vec![ty(&[128, 1, 1, 4], MemoryKind::CMX_NN)],
            );
            let sv_res = res(&ctx, sv);
            let out_res = res(&ctx, out_buff);
            let copy = add(
                &mut ctx,
                ("VPUIP", "Copy"),
                vec![sv_res, out_res],
                vec![ty(&[128, 1, 1, 4], MemoryKind::CMX_NN)],
            );
            let act = add(
                &mut ctx,
                ("memref", "alloc"),
                vec![],
                vec![ty(&[1, 16, 1, 128], MemoryKind::CMX_NN)],
            );
            let act_res = res(&ctx, act);
            let copy_res = res(&ctx, copy);
            let nce = add(
                &mut ctx,
                ("VPUIP", "NCEClusterTask"),
                vec![act_res, copy_res],
                vec![ty(&[1, 16, 1, 128], MemoryKind::CMX_NN)],
            );
            ctx.set_attr(
                nce,
                "operandSegmentSizes",
                Attribute::IntArray(vec![
                    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ]),
            );
            // NO is_zero_offset_weights_table — the guard fails
            copies.push(copy);
        }

        let before: Vec<bool> = copies.iter().map(|&c| ctx.op(c).block.is_some()).collect();
        let mut pass = OptimizeDmacopiesPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        let after: Vec<bool> = copies.iter().map(|&c| ctx.op(c).block.is_some()).collect();
        assert_eq!(
            before, after,
            "the pass is a no-op without the zero-offset prop"
        );
    }

    /// Edge collection: compute → Copy → {compute, compute} is a
    /// FanOut with entry/exit nodes and a validated DAG.
    #[test]
    fn edge_collection_fanout_topology() {
        let mut ctx = IrContext::default();
        let src = add(
            &mut ctx,
            ("memref", "alloc"),
            vec![],
            vec![ty(&[16, 1, 1, 1], MemoryKind::CMX_NN)],
        );
        let out_buff = add(
            &mut ctx,
            ("memref", "alloc"),
            vec![],
            vec![ty(&[16, 1, 1, 1], MemoryKind::DDR)],
        );
        let src_res = res(&ctx, src);
        let out_res = res(&ctx, out_buff);
        let copy = add(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![src_res, out_res],
            vec![ty(&[16, 1, 1, 1], MemoryKind::DDR)],
        );
        let copy_res = res(&ctx, copy);
        for _ in 0..2 {
            let c = add(
                &mut ctx,
                ("VPUIP", "NCEClusterTask"),
                vec![copy_res],
                vec![ty(&[1, 1, 1, 1], MemoryKind::DDR)],
            );
            ctx.set_attr(
                c,
                "operandSegmentSizes",
                Attribute::IntArray(vec![
                    1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ]),
            );
        }

        let collector = EdgeCollector::new();
        let collection = collector.collect(&ctx, ctx.module_block());
        assert_eq!(collection.edges.len(), 1);
        let edge = &collection.edges[0];
        assert!(edge.is_fan_out(), "one source, two targets");
        assert!(edge.validate(), "the collected edge validates");
        assert_eq!(edge.source_entry_nodes, vec![0]);
        assert_eq!(edge.target_exit_nodes.len(), 2);
    }

    /// getCopyReuseDirection (copy_reuse_candidate_collection.cpp:30-41):
    /// only DDR→CMX_NN.
    #[test]
    fn copy_reuse_direction_is_ddr_to_cmx_only() {
        let mut ctx = IrContext::default();
        let ddr = add(
            &mut ctx,
            ("memref", "alloc"),
            vec![],
            vec![ty(&[1], MemoryKind::DDR)],
        );
        let cmx = add(
            &mut ctx,
            ("memref", "alloc"),
            vec![],
            vec![ty(&[1], MemoryKind::CMX_NN)],
        );

        let ddr_res = res(&ctx, ddr);
        let cmx_res = res(&ctx, cmx);
        let d2c = add(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![ddr_res, cmx_res],
            vec![ty(&[1], MemoryKind::CMX_NN)],
        );
        let c2d = add(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![cmx_res, ddr_res],
            vec![ty(&[1], MemoryKind::DDR)],
        );
        let d2d = add(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![ddr_res, ddr_res],
            vec![ty(&[1], MemoryKind::DDR)],
        );
        assert_eq!(
            get_copy_reuse_direction(&ctx, d2c),
            Some(DmaDirectionType::DdrToCmx)
        );
        assert_eq!(get_copy_reuse_direction(&ctx, c2d), None);
        assert_eq!(get_copy_reuse_direction(&ctx, d2d), None);
    }

    /// EditPlan (edit_plan.cpp:13-60): duplicate replacements and
    /// duplicate erases are folded; verify rejects nothing valid.
    #[test]
    fn edit_plan_dedups_and_verifies() {
        let mut ctx = IrContext::default();
        let a = add(
            &mut ctx,
            ("memref", "alloc"),
            vec![],
            vec![ty(&[1], MemoryKind::DDR)],
        );
        let b = add(
            &mut ctx,
            ("memref", "alloc"),
            vec![],
            vec![ty(&[1], MemoryKind::DDR)],
        );
        let (va, vb) = (res(&ctx, a), res(&ctx, b));

        let mut plan = EditPlan::default();
        plan.replace_all_uses_with(va, vb);
        plan.replace_all_uses_with(va, vb); // dedup
        plan.erase_op(a);
        plan.erase_op(a); // dedup
        assert_eq!(plan.size(), 2);
        assert!(plan.verify());
    }
}
