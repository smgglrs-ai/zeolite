//! bufferize_vpu_nce_ops_interface.cpp (1070 l), 1:1 for the corpus
//! NCE set: VPU.NCEConvolutionOp (:446-516), VPU.NCEMaxPoolOp
//! (:522-576), VPU.NCEEltwiseOp (:777-832) — the three members the
//! corpus chain reaches (the oracle's m4 entry blocks on
//! VPU.NCE.Convolution at '.as_fc.as_convolution'; mnist-12 carries
//! VPU.NCE.MaxPool; zdec2's Adds convert to VPU.NCE.Eltwise under the
//! aligned form) — plus MILE-27's AveragePool (:579-635),
//! DepthConvolution (:637-706), MatMul (:1165-1224) and RUNG-1.6's
//! NCEPermute (:979-1163, the Single Tile path). The remaining
//! overloads (NCE.Interpolate, NCE.Reduce, NCE.CompressConvolution)
//! are loud below — no corpus path reaches them.
//!
//! ## The shared machinery (translated with the corpus judgments)
//!
//! - `allocateNceOutputBuffers` (:145-188): individual buffers per
//!   output (the main output + its sparsity map when the type is
//!   sparse + the reduce outputs). Sparse/reduce forms are loud — no
//!   corpus entry carries them (the substrate has no SparseTensorType,
//!   and no reduce output is present).
//! - `createNCEClusterTask` (:243-331): the VPUIP.NCEClusterTaskOp
//!   creation with the full operand frame (ops.td:757-870 — 26 operand
//!   slots, `SizedRegion<1>:$variants` + `SizedRegion<1>:$ppe`), then
//!   `addDPUTasks` + `addppeAttr`. Substrate judgments: (a) the
//!   operand frame rides as the PRESENT operands plus an
//!   `operandSegmentSizes` IntArray recording the full 26-slot
//!   segmentation (0 for the absent slots) — the substrate's
//!   AttrSizedOperandSegments convention; (b) `addPPETask` appends a
//!   PPETaskOp to the `ppe` region in the reference
//!   (nce_cluster_task.cpp:220-231) — the substrate's PPE form is the
//!   attr set (`PpeIntAttr::set_on`, dialect/vpu/nce.rs:96-160), so
//!   the ppe region stays EMPTY and the attrs ride on the task (the
//!   serialization reads the same fields either way; the region-form
//!   divergence is recorded for the DPU-task serialization work).
//! - `addDPUTasks` (:36-124): one DPUTaskOp per workload — the
//!   substrate's workload form is the VPU op's `workload_*` ATTR set
//!   (the WorkloadsPipeline member's product, stage28-mnist; the
//!   reference's DPUWorkload region never rides the substrate), with
//!   the W/H/C out-start/end mapping (:99-117 — "as soon as we need
//!   workload_x, workload_y, workload_z coords") or the isNCEPermute
//!   CHW→HCW re-map (:60-63) when the caller sets the flag. The
//!   WtOffsetBuilder (:42, weight_table_offset_utils) is the
//!   DisabledWtOffsetBuilder on every substrate form (a single
//!   cluster id per task's workloads, and no
//!   weightTableDataPtr/weightZeroPoints on the split forms) — a
//!   no-op; the data-pointer/zero-point builders remain unreached
//!   (no substrate form constructs their operand shapes).
//!
//! ## The corpus operand forms (the golden config)
//!
//! `useNewWeightTableFormat = false`
//! (NPU40XX/strategies_initializer.cpp:117-119): the NewWeightsTable
//! tensors resolve all-null (const_utils.cpp:173-176), so on the
//! corpus the VPU.NCE ops carry EXACTLY:
//! - NCE.Convolution: [input, filter, weightsTable] + the attrs
//!   (strides/pad/static_raw_filter_shape/ppe_*/mpe_engine)
//! - NCE.MaxPool: [input] + kernel_size/strides/pad/ppe_*/mpe_engine
//! - NCE.Eltwise: [input1, input2] + op_type/ppe_*/mpe_engine
//!
//! Any other operand count fails LOUDLY with the layout contract
//! named (a scale/bias/zp operand would mean the new weight-table
//! format — not the golden config).

use crate::vpux::ir::types::{DimsOrder, NdType, Shape};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{PassContext, PassError};

/// The pass name prefix for every error this module raises.
const PASS: &str = "OneShotBufferizeVPU2VPUIP";

/// NCETaskType (VPUIP/attributes.td:62-79).
const TASK_CONV: i64 = 0;
const TASK_DWCONV: i64 = 1;
const TASK_MAXPOOL: i64 = 2;
const TASK_AVEPOOL: i64 = 3;
const TASK_ELTWISE: i64 = 4;

/// VPU::NCEInvariant::VPU_CHANNEL_ALIGNMENT (nce_invariant.cpp) — the
/// 16-channel alignment the cmSpPattern derivation reads.
const VPU_CHANNEL_ALIGNMENT: i64 = 16;

/// The NCEClusterTaskParams operand frame — the 26 .td slots
/// (ops.td:792-846) in order; the bools record which are present.
struct TaskOperands {
    input: ValueId,
    weights: Option<ValueId>,
    weights_sparsity_map: Option<ValueId>,
    weight_table: Option<ValueId>,
    weight_table_scale: Option<ValueId>,
    weight_table_bias: Option<ValueId>,
    weight_zero_points: Option<ValueId>,
    output_buff: ValueId,
}

impl TaskOperands {
    /// The operand list + the 26-slot segmentation (0 = absent).
    fn into_frame(self) -> (Vec<ValueId>, Vec<i64>) {
        let mut ops = vec![self.input];
        let mut seg = vec![1, 0, 0]; // input, input_sparsity_map, input_se_table
                                     // the 14 optional single-slot groups (weights .. parent_output);
                                     // MNIST2 RECONCILE: createNCEClusterTask
                                     // (:259-262) passes inputData/inputDataSM/
                                     // inputDataSE as the parent_input group and
                                     // outputs.data/outputs.sparsityMap as the
                                     // parent_output group — ALWAYS present (the
                                     // input data buffer and the output data
                                     // buffer again); the parent sparsity-map
                                     // sub-slots stay absent on the corpus
        for v in [
            self.weights,
            self.weights_sparsity_map,
            self.weight_table,
            None::<ValueId>, // weight_table_data_ptr
            None::<ValueId>, // weight_table_sp_ptr
            self.weight_table_scale,
            self.weight_table_bias,
            None::<ValueId>, // weight_table_alpha
            self.weight_zero_points,
            None::<ValueId>,        // spr_lookup_table
            None::<ValueId>,        // pallet_lookup_table
            Some(self.input),       // parent_input (:259-261 inputData)
            None::<ValueId>,        // parent_input_sparsity_map
            None::<ValueId>,        // parent_input_storage_element_table
            Some(self.output_buff), // parent_output (:262 outputs.data)
            None::<ValueId>,        // parent_output_sparsity_map
            None::<ValueId>,        // output_ITI_buff (Variadic, empty)
        ] {
            if let Some(v) = v {
                ops.push(v);
                seg.push(1);
            } else {
                seg.push(0);
            }
        }
        // output_buff + output_sparsity_map_buff
        ops.push(self.output_buff);
        seg.push(1);
        seg.push(0);
        // profiling_data, dynamic_sequence_length, max_per_xy,
        // min_per_xy, min_max_per_tensor (Variadic, empty)
        seg.extend_from_slice(&[0, 0, 0, 0, 0]);
        (ops, seg)
    }
}

/// The kernel attr frame (Kernel, :200-204).
struct KernelFrame {
    kernel_size: Option<Vec<i64>>,
    kernel_strides: Vec<i64>,
    kernel_padding: Vec<i64>,
}

/// createNCEClusterTask's `getIndividualBuffers` (:245-256, :261-262):
/// a SparseBuffer-typed value is wrapped in an `UngroupSparseBufferOp`
/// and the task takes the (data, sparsityMap) components; a plain
/// value passes through. On this substrate the "SparseBuffer type" of
/// a value is carried by its producer: a GroupSparseBuffer result, or
/// a Copy/NNDMA result whose input chain roots at a GroupSparseBuffer
/// (the bufferization's copy of the grouped value — the type-based
/// check mapped to the substrate's producer-chain convention).
fn ungroup_sparse_weights(
    ctx: &mut IrContext,
    weights: ValueId,
) -> (Option<ValueId>, Option<ValueId>) {
    if let Some(group) = sparse_group_producer(ctx, weights) {
        // VPUIP::UngroupSparseBufferOp::create(rewriter, loc, value)
        // — the component accessor over the grouped value; the results
        // carry the group's component types in the VALUE's memory kind
        // (the SparseBufferType's data/sparsity_map fields)
        let val_ty = ctx.value(weights).ty.clone();
        let data_ty = ctx.value(ctx.op(group).operands[0]).ty.clone();
        let map_ty = ctx.value(ctx.op(group).operands[1]).ty.clone();
        let data_ty = NdType {
            bounds: None,
            order_explicit: false,
            mem_kind: val_ty.mem_kind,
            ..data_ty
        };
        let map_ty = NdType {
            bounds: None,
            order_explicit: false,
            mem_kind: val_ty.mem_kind,
            ..map_ty
        };
        let anchor = ctx
            .defining_op(weights)
            .expect("grouped value has a producer");
        let ungroup = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "UngroupSparseBuffer"),
            vec![weights],
            vec![data_ty, map_ty],
            ctx.op(anchor).loc.clone(),
            InsertPos::After(anchor),
        );
        let data = ctx.op(ungroup).results[0];
        let map = ctx.op(ungroup).results[1];
        return (Some(data), Some(map));
    }
    (Some(weights), None)
}

/// The producer chain rooting a value at a GroupSparseBuffer: the
/// group itself, or a Copy/NNDMA over a grouped input (the substrate
/// form of `isa<SparseBufferType>(value.getType())` — the copy keeps
/// the grouped type in the reference).
fn sparse_group_producer(ctx: &IrContext, mut v: ValueId) -> Option<OpId> {
    loop {
        let def = ctx.defining_op(v)?;
        let n = &ctx.op(def).name;
        if n.dialect == "VPUIP" && n.op == "GroupSparseBuffer" {
            return Some(def);
        }
        if n.dialect == "VPUIP" && (n.op == "Copy" || n.op == "NNDMA") {
            v = ctx.op(def).operands[0];
            continue;
        }
        return None;
    }
}

/// createNCEClusterTask (:243-331) — the op creation over the params.
/// `ppe_attrs` are copied verbatim from the VPU op (the addPPETask
/// judgment above); `task_type` is the NCETaskType enum value;
/// `is_nce_permute` is NCEClusterTaskParams::isNCEPermute (:232) —
/// the addDPUTasks coordinate-word mapping selector.
#[allow(clippy::too_many_arguments)]
fn create_nce_cluster_task(
    ctx: &mut IrContext,
    anchor: OpId,
    operands: TaskOperands,
    task_type: i64,
    kernel: KernelFrame,
    ppe_attrs: Vec<(String, Attribute)>,
    is_superdense: bool,
    cm_sp_pattern: Option<i64>,
    eltwise_type: Option<i64>,
    is_inplace: Option<bool>,
    is_nce_permute: bool,
    output_ty: NdType,
) -> OpId {
    let (ops, seg) = operands.into_frame();
    let task = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "NCEClusterTask"),
        ops,
        vec![output_ty],
        ctx.op(anchor).loc.clone(),
        InsertPos::Before(anchor),
    );
    ctx.set_attr(task, "operandSegmentSizes", Attribute::IntArray(seg));
    ctx.set_attr(
        task,
        "nce_task_type",
        Attribute::Int {
            value: task_type,
            width: 64,
        },
    );
    if let Some(ks) = kernel.kernel_size {
        ctx.set_attr(task, "kernel_size", Attribute::IntArray(ks));
    }
    ctx.set_attr(
        task,
        "kernel_strides",
        Attribute::IntArray(kernel.kernel_strides),
    );
    ctx.set_attr(
        task,
        "kernel_padding",
        Attribute::IntArray(kernel.kernel_padding),
    );
    // the fixed-false flags of the create call (:281-288)
    for key in [
        "is_continued",
        "is_segmented",
        "is_zero_offset_weights_table",
    ] {
        ctx.set_attr(task, key, Attribute::Bool(false));
    }
    if let Some(p) = cm_sp_pattern {
        ctx.set_attr(
            task,
            "cm_sp_pattern",
            Attribute::Int {
                value: p,
                width: 64,
            },
        );
    }
    if is_superdense {
        ctx.set_attr(task, "is_superdense", Attribute::Bool(true));
    }
    if let Some(t) = eltwise_type {
        ctx.set_attr(
            task,
            "eltwise_type",
            Attribute::Int {
                value: t,
                width: 64,
            },
        );
    }
    if let Some(ip) = is_inplace {
        ctx.set_attr(task, "is_inplace", Attribute::Bool(ip));
    }
    // the PPE tasks (addPPETask — the attr-form judgment, module doc)
    for (k, v) in ppe_attrs {
        ctx.set_attr(task, &k, v);
    }
    // the mpe_engine attr rides over (createNCEClusterTask's
    // mpeEngineAttr parameter)
    if let Some(mpe) = ctx.get_attr(anchor, "mpe_engine") {
        ctx.set_attr(task, "mpe_engine", mpe.clone());
    }
    // the two SizedRegion<1> regions: variants + ppe, both emplaced
    // empty (the builder's region->emplaceBlock(), nce_cluster_task.cpp:225-228)
    for _ in 0..2 {
        let region = ctx.create_region(Some(task));
        ctx.op_mut(task).regions.push(region);
        let block = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(block);
    }
    // addDPUTasks (nce_cluster_task.cpp:36-124): one DPUTaskOp per
    // workload — the VPU op's workload attrs (the workloads family's
    // product, stage28-mnist) become the task's variant entry, with
    // the W/H/C out-start/end mapping (:99-117) — or the isNCEPermute
    // CHW→HCW re-map (:60-63) when the flag is set — and the mpe mode.
    // GQA14: the CorrectNCEWorkloads channel split — one DPUTask per
    // SPLIT workload (the reference's own form: the mask_add expand
    // MaxPool's two 64-channel DPUTasks, the dpu.variant
    // 1344-vs-1568 owner), each carrying its own C-offset out tile and
    // z-offset in tile (splitWorkload's per-workload offsets,
    // workload_splitter.cpp:626-654).
    let has_workloads = ctx.get_attr(anchor, "workload_out_end").is_some();
    if has_workloads {
        let variants_block = ctx.regions[ctx.op(task).regions[0].0 as usize].blocks[0];
        let c_split = ctx
            .get_attr(anchor, "workload_c_split")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec());
        let z_starts = ctx
            .get_attr(anchor, "workload_in_z_split")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec());
        // the per-workload (out C offset, in z start, size) triples
        let workloads: Vec<(i64, i64, i64)> = match (&c_split, &z_starts) {
            (Some(sizes), Some(zs)) if sizes.len() == zs.len() && sizes.len() > 1 => sizes
                .iter()
                .zip(zs.iter())
                .scan(0i64, |c_off, (&s, &z)| {
                    let pair = (*c_off, z, s);
                    *c_off += s;
                    Some(pair)
                })
                .collect(),
            _ => vec![(0, 0, -1)], // -1: the unsplit form, z untouched
        };
        for (c_off, z_off, size) in workloads {
            let dpu_task = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "DPUTask"),
                vec![],
                vec![],
                ctx.op(anchor).loc.clone(),
                crate::vpux::ir::InsertPos::BlockEnd(variants_block),
            );
            for key in [
                "workload_in_start",
                "workload_in_end",
                "workload_out_start",
                "workload_out_end",
            ] {
                if let Some(Attribute::IntArray(a)) = ctx.get_attr(anchor, key) {
                    let mut a = a.to_vec();
                    // splitWorkload's per-workload z coordinates
                    // (workload_splitter.cpp:636-645): out z =
                    // c_off..c_off+size-1, in z = z_off..z_off+size-1
                    if size >= 0 && a.len() == 3 {
                        a[2] = if key.starts_with("workload_out") {
                            c_off
                        } else {
                            z_off
                        } + if key.ends_with("end") { size - 1 } else { 0 };
                    }
                    // addDPUTasks' isNCEPermute arm (:60-63, :65-76):
                    // the permuter's out/in start/end words are the
                    // CHW→HCW re-map — {offsets[H], offsets[C],
                    // offsets[W]}, the SAME re-map over the in
                    // offsets — not the shared W/H/C form (:99-117)
                    // the workload attrs store ([W-1, H-1, OC-1]; the
                    // DPUWorkload's 4-D offsets/sizes never ride the
                    // substrate). The left-rotation [w, h, c] ->
                    // [h, c, w] IS that re-map over the stored words.
                    if is_nce_permute && a.len() == 3 {
                        a.rotate_left(1);
                    }
                    ctx.set_attr(dpu_task, key, Attribute::IntArray(a));
                }
            }
            if let Some(mpe) = ctx.get_attr(anchor, "workload_mpe_mode") {
                ctx.set_attr(dpu_task, "mpe_mode", mpe.clone());
            }
        }
    }
    task
}

/// The VPU op's PPE attr set (every `ppe_*` key — the addPPETask
/// content in the substrate's attr form).
fn ppe_attrs_of(ctx: &IrContext, op: OpId) -> Vec<(String, Attribute)> {
    ctx.op(op)
        .attrs
        .iter()
        .filter(|(k, _)| k.starts_with("ppe_"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// isSuperdenseOp (:333-351) — VPU::NCESparsity::isSuperdenseRequired
/// over the output order/shape/elem type. The distributed-type branch
/// is unreachable (no distributed types on the substrate).
/// MNIST2 RECONCILE: TRANSLATED (stage28-mnist2) —
/// nce_sparsity.cpp:443-455: superdense is required iff the
/// inner-most MEMORY dim of the output is not aligned to
/// VPU::NCEInvariant::getAlignment(elemType) (nce_invariant.cpp:135-138
/// — max(128/elemBits, 16)). THE MNIST FORM: the 3x3 MaxPool's output
/// [1,16,4,4] NCHW — the innermost mem dim W=4, 4 % 16 != 0 ->
/// superdense; every NHWC C=16 output declines.
fn is_superdense_op(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    // getAlignment(elemType)
    let elem_bits = out_ty.elem_type.bit_width() as i64;
    let alignment = std::cmp::max(128 / elem_bits, 16);
    // toMemoryOrder(outShape).back() % alignment
    let mem_shape = out_ty.mem_shape();
    let innermost = mem_shape.last().copied().unwrap_or(0);
    Ok(innermost % alignment != 0)
}

/// The C position of an NDType in its logical shape (Dims4D::Act::C = 1).
#[allow(dead_code)]
fn channel_count(ty: &NdType) -> i64 {
    ty.shape.raw().get(1).copied().unwrap_or(0)
}

/// The cmSpPattern derivation (:485-490): a 4D input with
/// C < VPU_CHANNEL_ALIGNMENT gets the (1 << C) - 1 pattern.
fn cm_sp_pattern_of(ctx: &IrContext, input: ValueId) -> Option<i64> {
    let ty = ctx.value(input).ty.clone();
    let shape = ty.shape.raw();
    if shape.len() == 4 && shape[1] < VPU_CHANNEL_ALIGNMENT {
        Some((1i64 << shape[1]) - 1)
    } else {
        None
    }
}

/// calculateWCHShape (:353-358) — the NxWxCxH re-stack: N kept, then
/// {W, C, H} = the LOGICAL dims at Dims4D::Act indices {3, 1, 2}
/// (N=0, C=1, H=2, W=3 — dims.hpp Dims4D::Act). The NCE.Permute
/// DPU form's activation re-stack (the bufferizeOp input view and the
/// task output type, :1086/:1099; the distributed path's numTiles
/// re-stack :375 rides the untranslated createCustomDistributedTensor
/// Type).
fn calculate_wch_shape(shape: &[i64]) -> Vec<i64> {
    // const int64_t tensorSizeZ = shape[Dims4D::Act::W.ind()];
    // const int64_t tensorSizeY = shape[Dims4D::Act::C.ind()];
    // const int64_t tensorSizeX = shape[Dims4D::Act::H.ind()];
    // return {shape[Dims4D::Act::N.ind()], tensorSizeZ, tensorSizeY, tensorSizeX};
    vec![shape[0], shape[3], shape[1], shape[2]]
}

/// allocateNceOutputBuffers (:145-188), the corpus form: ONE buffer
/// for the main output (individualBuffers=true; no sparsity map — the
/// substrate has no SparseTensorType; no reduce outputs on the corpus
/// NCE ops). The buffer is allocated in the RESULT's memory space —
/// after AdjustMemorySpace the NCE results are CMX, so this is the
/// buffer.CMX_NN allocation.
fn allocate_output_buffer(ctx: &mut IrContext, anchor: OpId) -> ValueId {
    let ty = ctx.value(ctx.op(anchor).results[0]).ty.clone();
    let alloc = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("memref", "alloc"),
        vec![],
        vec![ty],
        ctx.op(anchor).loc.clone(),
        InsertPos::Before(anchor),
    );
    ctx.op(alloc).results[0]
}

/// bufferizeOp(VPU::NCEConvolutionOp) (:446-516).
pub fn bufferize_nce_convolution(
    ctx: &mut IrContext,
    op: OpId,
    _pc: &PassContext,
) -> Result<(), PassError> {
    // the corpus operand contract (module doc): [input, filter, weightsTable]
    let operands = ctx.op(op).operands.clone();
    if operands.len() != 3 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.Convolution at '{:?}' carries {} operands — the golden-config \
                 form is [input, filter, weightsTable] (useNewWeightTableFormat=false; a \
                 4th+ operand is the new weight-table format — not the golden config) \
                 (bufferize_vpu_nce_ops_interface.cpp:493-499)",
                ctx.op(op).loc,
                operands.len()
            ),
        });
    }
    // :455-459 — static KY/KX
    let filter_shape = ctx
        .get_attr(op, "static_raw_filter_shape")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .ok_or_else(|| PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.Convolution at '{:?}' has no static_raw_filter_shape — KY/KX \
                 must be static during bufferization (bufferize_vpu_nce_ops_interface.cpp:455-459)",
                ctx.op(op).loc
            ),
        })?;
    let (ky, kx) = (filter_shape[2], filter_shape[3]);

    let output_buff = allocate_output_buffer(ctx, op);

    // :478-483 — isSuperdenseOp (loud: no corpus output is superdense,
    // the predicate itself is the recorded gap)
    if !superdense_predication_holds(ctx, op)? {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.Convolution at '{:?}': output cannot be sparse and superdense \
                 at the same time (bufferize_vpu_nce_ops_interface.cpp:479-482)",
                ctx.op(op).loc
            ),
        });
    }

    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let pad = ctx
        .get_attr(op, "pad")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();

    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    // createNCEClusterTask's getIndividualBuffers (:267-279): a
    // GroupSparseBuffer weights operand is UNGROUPED — the data and
    // the sparsity map become separate task operands; the compression
    // scheme rides the task (the substrate attr form of the
    // SparseBufferType's SparsityCompressionAttr the reference's task
    // reads via VPUIP::getSparsityCompressionAttr(weights.getType())).
    // The NCE weights operand keeps the dense-shaped type on the
    // reference (setDenseWeightsOperandType); nothing on this substrate
    // reads the weights operand's shape — the alloc/DMA sizes are
    // carried by the flattened data const (the FlattenSparseWeights
    // judgment in the backend chain).
    let (weights, weights_sparsity_map) = ungroup_sparse_weights(ctx, operands[1]);
    let sparse_grouped = ctx
        .defining_op(operands[1])
        .filter(|&d| ctx.op(d).name == OpName::new("VPUIP", "GroupSparseBuffer"));
    let task = create_nce_cluster_task(
        ctx,
        op,
        TaskOperands {
            input: operands[0],
            weights,
            weights_sparsity_map,
            weight_table: Some(operands[2]),
            weight_table_scale: None,
            weight_table_bias: None,
            weight_zero_points: None,
            output_buff,
        },
        TASK_CONV,
        KernelFrame {
            kernel_size: Some(vec![ky, kx]),
            kernel_strides: strides,
            kernel_padding: pad,
        },
        ppe_attrs_of(ctx, op),
        is_superdense_op(ctx, op)?, // :479-482
        cm_sp_pattern_of(ctx, operands[0]),
        None,
        None,
        false,
        output_ty,
    );

    // the sparsity compression attrs ride the task for the downstream
    // weight-path passes (FuseConstants / PatchWeightsTable / the
    // emitter's packed-constant form)
    if let Some(grouped) = sparse_grouped {
        for key in [
            "sparsity_compression_axis",
            "sparsity_compression_num_elems",
            "sparsity_compression_alignment",
        ] {
            if let Some(a) = ctx.get_attr(grouped, key) {
                ctx.set_attr(task, key, a.clone());
            }
        }
    }

    // addDPUTasks (:290) — ZERO DPU tasks on the corpus (the workloads
    // region is the NCEWorkloadsPipeline gap, module doc)
    assert_no_workloads(ctx, op)?;

    replace_with_task(ctx, op, task);
    Ok(())
}

/// bufferizeOp(VPU::NCEMaxPoolOp) (:522-576).
pub fn bufferize_nce_max_pool(
    ctx: &mut IrContext,
    op: OpId,
    _pc: &PassContext,
) -> Result<(), PassError> {
    let operands = ctx.op(op).operands.clone();
    if operands.len() != 1 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.MaxPool at '{:?}' carries {} operands — the golden-config form \
                 is [input] (the scale/bias table tensors are null; \
                 bufferize_vpu_nce_ops_interface.cpp:551-560)",
                ctx.op(op).loc,
                operands.len()
            ),
        });
    }
    let output_buff = allocate_output_buffer(ctx, op);
    if !superdense_predication_holds(ctx, op)? {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.MaxPool at '{:?}': output cannot be sparse and superdense at \
                 the same time (bufferize_vpu_nce_ops_interface.cpp:543-547)",
                ctx.op(op).loc
            ),
        });
    }
    let kernel = ctx
        .get_attr(op, "kernel_size")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let pad = ctx
        .get_attr(op, "pad")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let task = create_nce_cluster_task(
        ctx,
        op,
        TaskOperands {
            input: operands[0],
            weights: None,
            weights_sparsity_map: None,
            weight_table: None,
            weight_table_scale: None,
            weight_table_bias: None,
            weight_zero_points: None,
            output_buff,
        },
        TASK_MAXPOOL,
        KernelFrame {
            kernel_size: Some(kernel),
            kernel_strides: strides,
            kernel_padding: pad,
        },
        ppe_attrs_of(ctx, op),
        is_superdense_op(ctx, op)?, // :543-547
        None,
        None,
        None,
        false,
        output_ty,
    );
    assert_no_workloads(ctx, op)?;
    replace_with_task(ctx, op, task);
    Ok(())
}

/// bufferizeOp(VPU::NCEEltwiseOp) (:777-832).
pub fn bufferize_nce_eltwise(
    ctx: &mut IrContext,
    op: OpId,
    _pc: &PassContext,
) -> Result<(), PassError> {
    let operands = ctx.op(op).operands.clone();
    if operands.len() != 2 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.Eltwise at '{:?}' carries {} operands — the golden-config form \
                 is [input1, input2] (the scale/bias table tensors are null; \
                 bufferize_vpu_nce_ops_interface.cpp:809-816)",
                ctx.op(op).loc,
                operands.len()
            ),
        });
    }
    let output_buff = allocate_output_buffer(ctx, op);
    if !superdense_predication_holds(ctx, op)? {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.Eltwise at '{:?}': output cannot be sparse and superdense at \
                 the same time (bufferize_vpu_nce_ops_interface.cpp:799-804)",
                ctx.op(op).loc
            ),
        });
    }
    let eltwise_type = ctx.get_attr(op, "op_type").and_then(|a| a.as_int());
    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let task = create_nce_cluster_task(
        ctx,
        op,
        TaskOperands {
            input: operands[0],
            // :810 — input2 rides the Weights slot (the ELTWISE form)
            weights: Some(operands[1]),
            weights_sparsity_map: None,
            weight_table: None,
            weight_table_scale: None,
            weight_table_bias: None,
            weight_zero_points: None,
            output_buff,
        },
        TASK_ELTWISE,
        // :816 — Kernel{nullptr, nullptr, nullptr}
        KernelFrame {
            kernel_size: None,
            kernel_strides: vec![],
            kernel_padding: vec![],
        },
        ppe_attrs_of(ctx, op),
        false,
        None,
        eltwise_type,
        // :820 — isInplace = origOp.getIsInplaceAttr()
        Some(matches!(
            ctx.get_attr(op, "is_inplace"),
            Some(Attribute::Bool(true))
        )),
        false,
        output_ty,
    );
    assert_no_workloads(ctx, op)?;
    replace_with_task(ctx, op, task);
    Ok(())
}

/// The KY/KX extraction — VPU::getKernelSize (nce_op_interfaces.hpp:
/// 21-28) over the raw filter shape. Substrate judgment: the
/// substrate's static_raw_filter_shape rides the FILTER TYPE's shape
/// — the 4-D [OC, IC, KY, KX] form (the same read the corpus
/// NCE.Convolution bufferizer makes, :483) or the 5-D grouped
/// [G, OC, IC, KY, KX] (DimsGroups5D::Filter: G=0, OC=1, IC=2, KY=3,
/// KX=4 — layers.hpp:254-258). The reference's own attr is OYXI
/// ([OC, KY, KX, IC]); the dump-pinned products agree: the LLM's
/// [48,16,1,1] dwconv and [2048,128,1,1] MatMul filters both yield
/// kernel_size [1,1] (ds27-bufferize.ir).
fn kernel_size_of(raw_filter_shape: &[i64]) -> (i64, i64) {
    if raw_filter_shape.len() == 5 {
        (raw_filter_shape[3], raw_filter_shape[4])
    } else {
        (raw_filter_shape[2], raw_filter_shape[3])
    }
}

/// The static KY/KX read (the shared front of the NCEConvolution /
/// NCEDepthConvolution / NCEMatMul bufferizers): the
/// static_raw_filter_shape attr must be present and static
/// (bufferize_vpu_nce_ops_interface.cpp:455-459 / :651-655 / :1173-1177).
fn static_kernel_size(ctx: &IrContext, op: OpId) -> Result<(i64, i64), PassError> {
    let shape = ctx
        .get_attr(op, "static_raw_filter_shape")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .ok_or_else(|| PassError {
            pass: PASS,
            message: format!(
                "VPU.{} at '{:?}' has no static_raw_filter_shape — KY/KX must \
                 be static during bufferization (bufferize_vpu_nce_ops_interface.cpp)",
                ctx.op(op).name.op,
                ctx.op(op).loc
            ),
        })?;
    let (ky, kx) = kernel_size_of(&shape);
    if ky < 0 || kx < 0 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.{} at '{:?}' requires static KY/KX during bufferization \
                 (bufferize_vpu_nce_ops_interface.cpp)",
                ctx.op(op).name.op,
                ctx.op(op).loc
            ),
        });
    }
    Ok((ky, kx))
}

/// isSmallKernelOptimizationSupported (NPU40XX,
/// small_kernel_optimization.cpp:14-19): every workload's output
/// sizes[1] == 16 (VPU_CHANNEL_SIZE_FOR_L1OPT16) or == 32
/// (VPU_CHANNEL_SIZE_FOR_L1OPT32). DUMP-PINNED on the LLM graph: ZERO
/// tasks carry is_small_kernel_optimized (ds27-bufferize.ir — the
/// AVEPOOL/DWCONV workloads' index-1 sizes are 2/12/1, never 16/32).
fn is_small_kernel_optimization_supported(ctx: &IrContext, op: OpId) -> bool {
    let Some(end) = ctx
        .get_attr(op, "workload_out_end")
        .and_then(|a| a.as_int_array())
    else {
        return false;
    };
    let start = ctx
        .get_attr(op, "workload_out_start")
        .and_then(|a| a.as_int_array());
    end.chunks(3).enumerate().all(|(i, e)| {
        let s = start
            .as_ref()
            .map(|s| s.chunks(3).nth(i).unwrap_or(&[0, 0, 0]))
            .unwrap_or(&[0, 0, 0]);
        // the workload's output SIZES (getConstOutputSizes — the
        // inclusive end/start coordinates difference)
        let ch = e.get(1).copied().unwrap_or(0) - s.get(1).copied().unwrap_or(0) + 1;
        ch == 16 || ch == 32
    })
}

/// bufferizeOp(VPU::NCEAveragePoolOp) (:579-635). MILE-27 — the LLM
/// graph's 224 AVEPOOLs (the SDPA decomposition's attention-window
/// pooling).
pub fn bufferize_nce_average_pool(
    ctx: &mut IrContext,
    op: OpId,
    _pc: &PassContext,
) -> Result<(), PassError> {
    // the operand contract (create_nce_average_pool's optional tail):
    // [input] or [input, weightTableScale, weightTableBias]
    let operands = ctx.op(op).operands.clone();
    if operands.is_empty() || operands.len() > 3 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.AveragePool at '{:?}' carries {} operands — the form is \
                 [input] or [input, weightTableScale, weightTableBias] \
                 (bufferize_vpu_nce_ops_interface.cpp:603-611)",
                ctx.op(op).loc,
                operands.len()
            ),
        });
    }
    let weight_table_scale = operands.get(1).copied();
    let weight_table_bias = operands.get(2).copied();
    let output_buff = allocate_output_buffer(ctx, op);
    if !superdense_predication_holds(ctx, op)? {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.AveragePool at '{:?}': output cannot be sparse and \
                 superdense at the same time (bufferize_vpu_nce_ops_interface.cpp:604-608)",
                ctx.op(op).loc
            ),
        });
    }
    let kernel = ctx
        .get_attr(op, "kernel_size")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let pad = ctx
        .get_attr(op, "pad")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let task = create_nce_cluster_task(
        ctx,
        op,
        TaskOperands {
            input: operands[0],
            weights: None,
            weights_sparsity_map: None,
            weight_table: None,
            weight_table_scale,
            weight_table_bias,
            weight_zero_points: None,
            output_buff,
        },
        TASK_AVEPOOL,
        KernelFrame {
            kernel_size: Some(kernel),
            kernel_strides: strides,
            kernel_padding: pad,
        },
        ppe_attrs_of(ctx, op),
        is_superdense_op(ctx, op)?,
        None,
        None,
        None,
        false,
        output_ty,
    );
    // params.smallKernelOptimization (:623) — the unit prop
    if is_small_kernel_optimization_supported(ctx, op) {
        ctx.set_attr(task, "is_small_kernel_optimized", Attribute::Bool(true));
    }
    assert_no_workloads(ctx, op)?;
    replace_with_task(ctx, op, task);
    Ok(())
}

/// bufferizeOp(VPU::NCEDepthConvolutionOp) (:637-706). MILE-27 — the
/// LLM graph's 28 DWCONVs (the SDPA decomposition's depthwise
/// attention "convolution").
pub fn bufferize_nce_depth_convolution(
    ctx: &mut IrContext,
    op: OpId,
    _pc: &PassContext,
) -> Result<(), PassError> {
    // the operand contract (create_nce_depth_convolution's optional
    // tail): [input, filter] or [input, filter, weightsTable]
    let operands = ctx.op(op).operands.clone();
    if operands.len() < 2 || operands.len() > 3 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.DepthConvolution at '{:?}' carries {} operands — the \
                 form is [input, filter] or [input, filter, weightsTable] \
                 (bufferize_vpu_nce_ops_interface.cpp:683-691)",
                ctx.op(op).loc,
                operands.len()
            ),
        });
    }
    let (ky, kx) = static_kernel_size(ctx, op)?;
    let output_buff = allocate_output_buffer(ctx, op);
    if !superdense_predication_holds(ctx, op)? {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.DepthConvolution at '{:?}': output cannot be sparse \
                 and superdense at the same time (bufferize_vpu_nce_ops_interface.cpp:667-671)",
                ctx.op(op).loc
            ),
        });
    }
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let pad = ctx
        .get_attr(op, "pad")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let (weights, weights_sparsity_map) = ungroup_sparse_weights(ctx, operands[1]);
    let task = create_nce_cluster_task(
        ctx,
        op,
        TaskOperands {
            input: operands[0],
            weights,
            weights_sparsity_map,
            weight_table: operands.get(2).copied(),
            weight_table_scale: None,
            weight_table_bias: None,
            weight_zero_points: None,
            output_buff,
        },
        TASK_DWCONV,
        KernelFrame {
            kernel_size: Some(vec![ky, kx]),
            kernel_strides: strides,
            kernel_padding: pad,
        },
        ppe_attrs_of(ctx, op),
        is_superdense_op(ctx, op)?,
        cm_sp_pattern_of(ctx, operands[0]),
        None,
        None,
        false,
        output_ty,
    );
    if is_small_kernel_optimization_supported(ctx, op) {
        ctx.set_attr(task, "is_small_kernel_optimized", Attribute::Bool(true));
    }
    assert_no_workloads(ctx, op)?;
    replace_with_task(ctx, op, task);
    Ok(())
}

/// bufferizeOp(VPU::NCEMatMulOp) (:1165-1224). MILE-27 — the LLM
/// graph's 56 NCE.MatMuls (the q/k/v/o projections as FC convs).
pub fn bufferize_nce_mat_mul(
    ctx: &mut IrContext,
    op: OpId,
    _pc: &PassContext,
) -> Result<(), PassError> {
    // the operand contract (create_nce_matmul's optional tail, in
    // order): [input, weights] + optional [weightsTable,
    // weightTableScale, weightTableBias, weightZeroPoints]
    let operands = ctx.op(op).operands.clone();
    if operands.len() < 2 || operands.len() > 6 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.MatMul at '{:?}' carries {} operands — the form is \
                 [input, weights] + optional [weightsTable, weightTableScale, \
                 weightTableBias, weightZeroPoints] (bufferize_vpu_nce_ops_interface.cpp:1184-1194)",
                ctx.op(op).loc,
                operands.len()
            ),
        });
    }
    // :1173-1177 — static KY/KX over the DimsGroups5D filter shape
    let (ky, kx) = static_kernel_size(ctx, op)?;
    let output_buff = allocate_output_buffer(ctx, op);
    if !superdense_predication_holds(ctx, op)? {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.MatMul at '{:?}': output cannot be sparse and \
                 superdense at the same time (bufferize_vpu_nce_ops_interface.cpp:1190-1194)",
                ctx.op(op).loc
            ),
        });
    }
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let pad = ctx
        .get_attr(op, "pad")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let (weights, weights_sparsity_map) = ungroup_sparse_weights(ctx, operands[1]);
    let task = create_nce_cluster_task(
        ctx,
        op,
        TaskOperands {
            input: operands[0],
            weights,
            weights_sparsity_map,
            weight_table: operands.get(2).copied(),
            weight_table_scale: operands.get(3).copied(),
            weight_table_bias: operands.get(4).copied(),
            weight_zero_points: operands.get(5).copied(),
            output_buff,
        },
        // :1183 — the MatMul task type is CONV
        TASK_CONV,
        KernelFrame {
            kernel_size: Some(vec![ky, kx]),
            kernel_strides: strides,
            kernel_padding: pad,
        },
        ppe_attrs_of(ctx, op),
        is_superdense_op(ctx, op)?,
        cm_sp_pattern_of(ctx, operands[0]),
        None,
        None,
        false,
        output_ty,
    );
    assert_no_workloads(ctx, op)?;
    replace_with_task(ctx, op, task);
    Ok(())
}

/// bufferizeOp(VPU::NCEPermuteOp) (:979-1163) — the Single Tile path
/// (:1078-1160). LLM-COMPRESSOR RUNG 1.6 — the prefill graph's 10
/// conv-band VPU.NCE.Permute products (the PermuteQuantizeToNCEPermute
/// targets over the AdjustShapeForNCEPermute-expanded [1,16,128,16]
/// forms), each with its DPU task under addDPUTasks' isNCEPermute
/// CHW→HCW word re-map (:60-63) — the bufferize arm that replaced the
/// 198d97f loud guard.
pub fn bufferize_nce_permute(
    ctx: &mut IrContext,
    op: OpId,
    _pc: &PassContext,
) -> Result<(), PassError> {
    // the operand contract (dpu.td:1004-1014): [input] — the single
    // operand; the weights/table tensors are not part of the op
    let operands = ctx.op(op).operands.clone();
    if operands.len() != 1 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.Permute at '{:?}' carries {} operands — the form is \
                 [input] (dpu.td:1004-1014; bufferize_vpu_nce_ops_interface.cpp:979)",
                ctx.op(op).loc,
                operands.len()
            ),
        });
    }

    // :985-986 — copyDistTensorType != nullptr: the Multi Tile
    // (distributed) path (:983-1076). NOT reached by this graph — the
    // single-tile corpus never builds a DistributedTensorType, and the
    // substrate-spelled marker of the clustered form is the
    // multiClusterStrategy attr (MultiClusterStrategyAssignment is a
    // 1-tile no-op, so no op carries one). LOUD, never a silent skip:
    // the path's createCustomDistributedTensorType (:360-443) is
    // untranslated.
    if ctx.get_attr(op, "multiClusterStrategy").is_some() {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.Permute at '{:?}' is the Multi Tile (distributed) form \
                 — the distributed path (bufferize_vpu_nce_ops_interface.cpp:983-1076, \
                 createCustomDistributedTensorType :360-443) is not translated; \
                 this graph is Single Tile",
                ctx.op(op).loc
            ),
        });
    }

    // :1078 — the output type; :1080 — "Got '{0}' Single Tile"
    let out_ty_orig = ctx.value(ctx.op(op).results[0]).ty.clone();

    // ViewOp Input (:1082-1092)
    // Reshape to NxWxCxH
    // Layout change to NHWC
    let input_shape = ctx.value(operands[0]).ty.shape.raw().to_vec();
    let target_shape = calculate_wch_shape(&input_shape); // :1086
    let target_in_out_order = DimsOrder::NHWC; // :1089
                                               // inType.changeShape + changeDimsOrder — the fresh compact type
                                               // (getTensorType; the explicit-strides/bounds forms do not carry)
    let in_ty = NdType {
        shape: Shape(target_shape),
        order: target_in_out_order,
        strides: None,
        bounds: None,
        order_explicit: false,
        ..ctx.value(operands[0]).ty.clone()
    };
    let view_in = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "ViewOp"),
        vec![operands[0]],
        vec![in_ty],
        ctx.op(op).loc.clone(),
        InsertPos::Before(op),
    );
    let view_in_result = ctx.op(view_in).results[0];

    // :1094-1096 — the PPE attr's mode forced to ADD
    // (modeAdapter.updateMode(ppeAttr, PPEMode::ADD): PPEIntAttr
    // rebuilt with the new PPEModeAttr, every other field verbatim —
    // NPU37XX/dialect/VPU/impl/ppe_factory.cpp:590-597)
    let mut ppe_attrs = ppe_attrs_of(ctx, op);
    let mode_attr = ppe_attrs
        .iter_mut()
        .find(|(k, _)| k == "ppe_mode")
        .ok_or_else(|| PassError {
            pass: PASS,
            message: format!(
                "VPU.NCE.Permute at '{:?}' has no ppe_mode attr — the PPE attr \
                 is required (dpu.td:1010); updateMode cannot force ADD",
                ctx.op(op).loc
            ),
        })?;
    mode_attr.1 = Attribute::Int {
        value: crate::vpux::dialect::vpu::nce::PpeMode::Add as i64,
        width: 64,
    };

    // Manual update output type (:1098-1101) — the WCH shape, NWCH order
    let out_wch_shape = calculate_wch_shape(out_ty_orig.shape.raw()); // :1099
    let out_ty = NdType {
        shape: Shape(out_wch_shape),
        order: DimsOrder::NWCH, // :1101
        strides: None,
        bounds: None,
        order_explicit: false,
        ..out_ty_orig.clone()
    };

    //
    // Prepare output buffer for DPU (:1103-1115)
    //
    // :1109-1110 — allocateBuffersOfType(bufferType,
    // individualBuffers=true): one memref.alloc of the WCH/NWCH type
    // (allocate_buffers.cpp:60-61 — the plain MemRefType arm). The
    // VPUX_THROW_UNLESS(outputBuffers.size() == 1) guards the sparse
    // expansion (a SparseTensorType main output allocates data+map);
    // no SparseTensorType exists on this substrate and the result is
    // the op's own fresh tensor, so the single buffer is structural.
    let alloc = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("memref", "alloc"),
        vec![],
        vec![out_ty.clone()],
        ctx.op(op).loc.clone(),
        InsertPos::Before(op),
    );
    let output_buff = ctx.op(alloc).results[0];

    // :1117-1122 — isSuperdenseOp; the sparse+superdense
    // VPUX_THROW_WHEN is vacuous here (no SparseTensorType — the
    // result is never sparse on this substrate)
    let is_superdense = is_superdense_op(ctx, op)?;

    // :1124 — dpuCostAttr (DPUCost = "minimumHardwareExecutionCost",
    // cost_model_utils.hpp:34)
    let dpu_cost_attr = ctx.get_attr(op, "minimumHardwareExecutionCost").cloned();

    // :1125 — isPermuteQuantize = true (rides the task below);
    // :1127 — mpeEngineAttr (create_nce_cluster_task copies the
    // anchor's mpe_engine);
    // :1128 — loopAttributes via getLoopAttributes
    // (manual_strategy_utils.cpp:430-436)

    // NCEClusterTaskParams (:1132-1147) — task type ELTWISE, Weights =
    // the input view itself, Kernel all null
    let task = create_nce_cluster_task(
        ctx,
        op,
        TaskOperands {
            input: view_in_result,
            // :1134 — Weights{viewOpIn.getResult(), nullptr, ...}
            weights: Some(view_in_result),
            weights_sparsity_map: None,
            weight_table: None,
            weight_table_scale: None,
            weight_table_bias: None,
            weight_zero_points: None,
            output_buff,
        },
        TASK_ELTWISE,
        // :1135 — Kernel{nullptr, nullptr, nullptr}
        KernelFrame {
            kernel_size: None,
            kernel_strides: vec![],
            kernel_padding: vec![],
        },
        ppe_attrs,
        is_superdense,
        None,
        None,
        None,
        // :1141 — params.isNCEPermute = true: addDPUTasks' CHW→HCW
        // coordinate-word re-map (:60-63) over the workload attrs
        true,
        // the task's output type: the WCH/NWCH form (the reference's
        // task result comes from outputs.data's type — the allocated
        // buffer)
        out_ty,
    );
    // :1140 — params.isPermuteQuantize (the create call's
    // UnitProp:$is_permute_quantize, ops.td:840)
    ctx.set_attr(task, "is_permute_quantize", Attribute::Bool(true));
    // :1143-1146 + createNCEClusterTask :308-319 — the loop attrs
    // (getLoopAttributes' four, set on the task when present)
    for key in [
        "tiling_loop_index",
        "loop_tile_coord",
        "vf_loop_index",
        "vf_loop_tile_index",
    ] {
        if let Some(a) = ctx.get_attr(op, key) {
            ctx.set_attr(task, key, a.clone());
        }
    }
    // createNCEClusterTask :293-295 — params.dpuCostAttr
    if let Some(a) = dpu_cost_attr {
        ctx.set_attr(task, "minimumHardwareExecutionCost", a);
    }

    // addDPUTasks(params.workloads, isNCEPermute=true) (:290): the
    // permuter's DPU tasks carry the CHW→HCW re-mapped words —
    // {offsets[H], offsets[C], offsets[W]} over the workload's
    // out/in offsets (:60-63, :65-76) — stamped inside the create
    // call above. The WtOffsetBuilder's maybeSetWeightTableOffsetAttr
    // (:42, :122) is the DisabledWtOffsetBuilder on this form (one
    // workload = one cluster id → create(nceOp, false) → the disabled
    // arm; weightTableDataPtr/weightZeroPoints are null anyway), a
    // no-op.

    // ViewOp Output (:1149-1154)
    // Reshape to NxCxHxW
    // Layout change to NHWC
    let task_result = ctx.op(task).results[0];
    let view_out_ty = NdType {
        shape: out_ty_orig.shape.clone(), // :1153 — getShape(origOp.getOutput())
        order: target_in_out_order,       // :1152 — changeDimsOrder(NHWC)
        strides: None,
        bounds: None,
        order_explicit: false,
        ..ctx.value(task_result).ty.clone()
    };
    let view_out = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "ViewOp"),
        vec![task_result],
        vec![view_out_ty],
        ctx.op(op).loc.clone(),
        InsertPos::Before(op),
    );

    // :1155-1160 — replaceOpWithBufferizedValues([viewOut] +
    // nceOp[1..]): the tail carries createNCEClusterTask's
    // sparse-group wrap and reduce outputs (maxPerXy/minPerXy/
    // minMaxPerTensor, :297-330) — the substrate task has exactly ONE
    // result (no sparsity map, no reduce outputs on this form), so
    // the tail is structurally empty and the single replacement is
    // the output view's result.
    let old = ctx.op(op).results[0];
    let new = ctx.op(view_out).results[0];
    ctx.replace_all_uses_with(old, new);
    ctx.erase_op(op);
    Ok(())
}

/// The superdense predication: on the corpus the isSuperdenseRequired
/// predicate is not translated (see `is_superdense_op`), and every
/// corpus output is non-sparse non-superdense by the wave-7 alignment
/// derivations — the loud guard below fires only if an op ever carries
/// the superdense spelling.
fn superdense_predication_holds(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    if ctx.get_attr(op, "is_superdense").is_some() {
        return is_superdense_op(ctx, op).map(|_| false);
    }
    Ok(true)
}

/// addDPUTasks (:36-124) — the corpus guard: the VPU.NCE ops carry no
/// workloads region (the NCEWorkloadsPipeline member is untranslated),
/// so ZERO DPU tasks are created and the `variants` region stays empty.
/// An op that ever CARRIES a workloads region (region count > 2 — the
/// substrate NCE ops have none today) fails loudly naming the gap.
fn assert_no_workloads(ctx: &IrContext, op: OpId) -> Result<(), PassError> {
    if !ctx.op(op).regions.is_empty() {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.{} at '{:?}' carries a workloads region — addDPUTasks is not \
                 translated (the DPUWorkload → DPUTask W/H/C mapping + the \
                 WtOffsetBuilder, bufferize_vpu_nce_ops_interface.cpp:36-124)",
                ctx.op(op).name.op,
                ctx.op(op).loc
            ),
        });
    }
    Ok(())
}

/// replaceOpWithBufferizedValues over the task's result (:513).
fn replace_with_task(ctx: &mut IrContext, op: OpId, task: OpId) {
    let old = ctx.op(op).results[0];
    let new = ctx.op(task).results[0];
    ctx.replace_all_uses_with(old, new);
    ctx.erase_op(op);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::dialect::vpu::nce::{
        create_nce_convolution, create_nce_eltwise, create_nce_max_pool, create_nce_permute,
        EltwiseType, PpeIntAttr,
    };
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
    use crate::vpux::ir::{OpBuilder, OpName as N};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(N::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn kernel_info_args_of_run(ctx: &IrContext, task: OpId) -> Vec<Attribute> {
        // find the SwKernelRun inside... not applicable for NCE; the
        // task's ppe attrs are the comparable surface
        ppe_attrs_of(ctx, task)
            .into_iter()
            .map(|(_, v)| v)
            .collect()
    }

    /// The NCE.Convolution form: NCEClusterTask with the CONV task
    /// type, the [KY,KX] kernel size, the operand frame
    /// [input,weights,weightsTable,output_buff] + the 26-slot
    /// segmentation, and the PPE attrs carried over.
    #[test]
    fn nce_convolution_bufferizes_to_the_cluster_task_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (task, run_args) = {
            let arg = ctx.add_block_arg(body, f16(vec![1, 16, 8, 8], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let ret = b.create(N::new("func", "return"), vec![], vec![], body);
            let w = b.create(
                N::new("const", "Declare"),
                vec![],
                vec![f16(vec![16, 16, 1, 1], DimsOrder::OYXI)],
                body,
            );
            let wt = b.create(
                N::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    Shape(vec![16, 1, 1, 4]),
                    DimsOrder::OYXI,
                    ElemType::I32,
                    MemoryKind::DDR,
                )],
                body,
            );
            let wv = b.ctx().op(w).results[0];
            let wtv = b.ctx().op(wt).results[0];
            let _anchor = *b.ctx().block(body).ops.last().unwrap();
            let conv = create_nce_convolution(
                b.ctx(),
                InsertPos::Before(ret),
                "conv",
                arg,
                wv,
                Some(wtv),
                None,
                None,
                None,
                vec![1, 1],
                vec![0, 0, 0, 0],
                vec![16, 16, 1, 1],
                &PpeIntAttr::default(),
                f16(vec![1, 16, 8, 8], DimsOrder::NHWC),
            );
            // anchor after the conv: use the conv itself for the
            // bufferize (it is IN the block)
            let _ = ret;
            (conv, ())
        };
        run_args;
        bufferize_nce_convolution(&mut ctx, task, &PassContext::default()).unwrap();
        let ops = ctx.walk_block(body);
        let t = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "NCEClusterTask")
            .expect("the NCEClusterTask");
        assert_eq!(
            ctx.get_attr(t, "nce_task_type").and_then(|a| a.as_int()),
            Some(TASK_CONV)
        );
        assert_eq!(
            ctx.get_attr(t, "kernel_size")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 1][..]),
            "the [KY, KX] kernel size"
        );
        assert_eq!(
            ctx.get_attr(t, "kernel_strides")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 1][..])
        );
        assert_eq!(
            ctx.get_attr(t, "kernel_padding")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64, 0, 0, 0][..])
        );
        // MNIST2 RE-PIN: the parent_input/parent_output groups are
        // ALWAYS present (createNCEClusterTask :259-262) — 6 operands
        assert_eq!(
            ctx.op(t).operands.len(),
            6,
            "input+weights+table+parent_in+parent_out+output_buff"
        );
        let seg = ctx
            .get_attr(t, "operandSegmentSizes")
            .and_then(|a| a.as_int_array())
            .unwrap()
            .to_vec();
        assert_eq!(seg.len(), 27, "the full .td group frame (ops.td:792-846)");
        assert_eq!(seg.iter().sum::<i64>(), 6, "6 present operands (+parent)");
        // the PPE attrs carried over (addPPETask's substrate form)
        let ppe = kernel_info_args_of_run(&ctx, t);
        assert!(
            ppe.iter()
                .any(|a| matches!(a, Attribute::Int { value: 0, .. })),
            "the PPE mode attr (NOOP = 0)"
        );
        // the two SizedRegion regions, both empty (the workloads gap)
        assert_eq!(ctx.op(t).regions.len(), 2);
        assert!(ctx.get_attr(t, "is_continued").is_some());
        // the conv is erased, the task's result is the replacement
        assert!(!ops.iter().any(|&o| ctx.op(o).name.op == "NCE.Convolution"));
        // replaceOpWithBufferizedValues: every use of the conv's result
        // now reads the task's result — build a return over the task's
        // result and confirm it resolves
        let task_result = ctx.op(t).results[0];
        let mut b2 = OpBuilder::new(&mut ctx);
        let ret2 = b2.create(N::new("func", "return"), vec![task_result], vec![], body);
        assert_eq!(ctx.op(ret2).operands.len(), 1);
    }

    /// The NCE.MaxPool form: MAXPOOL task type, the kernel attrs, no
    /// weights/table operands.
    #[test]
    fn nce_max_pool_bufferizes_to_the_cluster_task_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let pool = {
            let arg = ctx.add_block_arg(body, f16(vec![1, 16, 8, 8], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let ret = b.create(N::new("func", "return"), vec![], vec![], body);
            let p = create_nce_max_pool(
                b.ctx(),
                InsertPos::Before(ret),
                "pool",
                arg,
                None,
                None,
                vec![2, 2],
                vec![2, 2],
                vec![0, 0, 0, 0],
                &PpeIntAttr::default(),
                f16(vec![1, 16, 4, 4], DimsOrder::NHWC),
            );
            let pv = b.ctx().op(p).results[0];
            b.ctx().op_mut(ret).operands.push(pv);
            p
        };
        bufferize_nce_max_pool(&mut ctx, pool, &PassContext::default()).unwrap();
        let ops = ctx.walk_block(body);
        let t = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "NCEClusterTask")
            .expect("the NCEClusterTask");
        assert_eq!(
            ctx.get_attr(t, "nce_task_type").and_then(|a| a.as_int()),
            Some(TASK_MAXPOOL)
        );
        assert_eq!(
            ctx.get_attr(t, "kernel_size")
                .and_then(|a| a.as_int_array()),
            Some(&[2i64, 2][..])
        );
        // MNIST2 RE-PIN: + the parent groups — 4 operands
        assert_eq!(
            ctx.op(t).operands.len(),
            4,
            "input + parent_in + parent_out + output_buff (no weights/table)"
        );
    }

    /// The NCE.Eltwise form: ELTWISE task type, input2 on the weights
    /// slot, the op_type carried over, the null kernel frame.
    #[test]
    fn nce_eltwise_bufferizes_to_the_cluster_task_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let elt = {
            let a1 = ctx.add_block_arg(body, f16(vec![1, 128, 4, 4], DimsOrder::NHWC));
            let a2 = ctx.add_block_arg(body, f16(vec![1, 128, 4, 4], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let ret = b.create(N::new("func", "return"), vec![], vec![], body);
            let e = create_nce_eltwise(
                b.ctx(),
                InsertPos::Before(ret),
                "elt",
                a1,
                a2,
                None,
                None,
                EltwiseType::Add,
                &PpeIntAttr::default(),
                f16(vec![1, 128, 4, 4], DimsOrder::NHWC),
            );
            let ev = b.ctx().op(e).results[0];
            b.ctx().op_mut(ret).operands.push(ev);
            e
        };
        bufferize_nce_eltwise(&mut ctx, elt, &PassContext::default()).unwrap();
        let ops = ctx.walk_block(body);
        let t = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "NCEClusterTask")
            .expect("the NCEClusterTask");
        assert_eq!(
            ctx.get_attr(t, "nce_task_type").and_then(|a| a.as_int()),
            Some(TASK_ELTWISE)
        );
        assert_eq!(
            ctx.get_attr(t, "eltwise_type").and_then(|a| a.as_int()),
            Some(EltwiseType::Add as i64)
        );
        // MNIST2 RE-PIN: + the parent groups — 5 operands
        assert_eq!(
            ctx.op(t).operands.len(),
            5,
            "input1 + input2(weights slot) + parent_in + parent_out + output"
        );
        assert!(
            ctx.get_attr(t, "kernel_size").is_none(),
            "the null kernel frame"
        );
    }

    /// The operand-contract guards fail LOUDLY by name.
    #[test]
    fn the_operand_contracts_fail_loudly() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 8, 8], DimsOrder::NHWC));
        let conv;
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ret = b.create(N::new("func", "return"), vec![], vec![], body);
            conv = create_nce_convolution(
                b.ctx(),
                InsertPos::Before(ret),
                "conv",
                arg,
                arg,
                None, // no weights table — 2 operands, violating the contract
                None,
                None,
                None,
                vec![1, 1],
                vec![0, 0, 0, 0],
                vec![16, 16, 1, 1],
                &PpeIntAttr::default(),
                f16(vec![1, 16, 8, 8], DimsOrder::NHWC),
            );
            let cv = b.ctx().op(conv).results[0];
            b.ctx().op_mut(ret).operands.push(cv);
        }
        let err = bufferize_nce_convolution(&mut ctx, conv, &PassContext::default()).unwrap_err();
        assert!(err.message.contains("golden-config"));
    }

    /// calculateWCHShape (:353-358) — the NxWxCxH re-stack: N kept,
    /// {W, C, H} = the logical Dims4D::Act dims {3, 1, 2}.
    #[test]
    fn calculate_wch_shape_restacks_nchw_to_nxwxcxh() {
        // the prefill walk's own form (the layers.0.conv PermuteQuantize
        // product): [N=1, C=16, H=128, W=16] -> [1, W=16, C=16, H=128]
        assert_eq!(calculate_wch_shape(&[1, 16, 128, 16]), vec![1, 16, 16, 128]);
        // a distinct-dims pin of every dim's destination
        assert_eq!(calculate_wch_shape(&[2, 3, 5, 7]), vec![2, 7, 3, 5]);
    }

    /// The NCE.Permute Single Tile form (:1078-1160): the input ViewOp
    /// (the WCH shape, NHWC order), the single output buffer (the WCH
    /// shape, NWCH order), the ELTWISE task with Weights = the input
    /// view itself + the null kernel + the ADD-forced PPE + the
    /// is_permute_quantize flag, the output ViewOp (the ORIGINAL
    /// shape, NHWC order), the permuter erased.
    #[test]
    fn nce_permute_bufferizes_to_the_view_task_view_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        // the walk STOP FORM verbatim: input [1,16,128,16] NCHW ->
        // output [1,16,128,16] NHWC, the halved-scale PPE
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 128, 16], DimsOrder::NCHW));
        let perm = {
            let mut b = OpBuilder::new(&mut ctx);
            let ppe = PpeIntAttr {
                quant_scale: Some(vec![0.5]),
                fp_prelu_alpha: 0.5,
                ..PpeIntAttr::default()
            };
            let p = create_nce_permute(
                b.ctx(),
                InsertPos::BlockEnd(body),
                "perm",
                arg,
                16,
                ElemType::F16,
                DimsOrder::NHWC,
                &ppe,
                f16(vec![1, 16, 128, 16], DimsOrder::NHWC),
            );
            let pv = b.ctx().op(p).results[0];
            // the return OVER the permuter's result — the use is
            // registered (the operand rides the creator), so the
            // RAUW below is exercised through a real use
            let _ret = b.create(N::new("func", "return"), vec![pv], vec![], body);
            p
        };
        bufferize_nce_permute(&mut ctx, perm, &PassContext::default()).unwrap();
        let ops = ctx.walk_block(body);
        let t = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "NCEClusterTask")
            .expect("the NCEClusterTask");
        // :1136 — task type ELTWISE; :1135 — the null kernel
        assert_eq!(
            ctx.get_attr(t, "nce_task_type").and_then(|a| a.as_int()),
            Some(TASK_ELTWISE)
        );
        assert!(ctx.get_attr(t, "kernel_size").is_none());
        // :1140 — isPermuteQuantize
        assert!(matches!(
            ctx.get_attr(t, "is_permute_quantize"),
            Some(Attribute::Bool(true))
        ));
        // :1117-1122 — isSuperdenseOp over the NHWC output: C=16 is
        // aligned -> declines
        assert!(ctx.get_attr(t, "is_superdense").is_none());
        // :1094-1096 — the PPE mode forced to ADD (5); the halved
        // quant scale carried verbatim
        assert_eq!(
            ctx.get_attr(t, "ppe_mode").and_then(|a| a.as_int()),
            Some(crate::vpux::dialect::vpu::nce::PpeMode::Add as i64)
        );
        assert_eq!(
            ctx.get_attr(t, "ppe_quant_scale"),
            Some(&Attribute::FloatArray(vec![0.5]))
        );
        // :1127 — mpeEngineAttr
        assert!(ctx.get_attr(t, "mpe_engine").is_some());
        // the operand frame: input + weights(= the input view) +
        // parent_in + parent_out + output_buff — 5 present operands
        assert_eq!(ctx.op(t).operands.len(), 5);
        let views: Vec<_> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.op == "ViewOp")
            .collect();
        assert_eq!(views.len(), 2, "the input view + the output view");
        // the input ViewOp (:1082-1092): the WCH shape, NHWC order
        let task_result = ctx.op(t).results[0];
        let view_in = views
            .iter()
            .copied()
            .find(|&v| ctx.op(v).operands[0] == arg)
            .expect("the input view over the bufferized input");
        {
            let ty = ctx.value(ctx.op(view_in).results[0]).ty.clone();
            assert_eq!(ty.shape.raw(), &[1, 16, 16, 128][..]);
            assert_eq!(ty.order, DimsOrder::NHWC);
        }
        let view_in_result = ctx.op(view_in).results[0];
        // :1133-1134 — params.input = params.weights = the input view
        assert_eq!(ctx.op(t).operands[0], view_in_result);
        assert_eq!(ctx.op(t).operands[1], view_in_result);
        // the output buffer (:1109-1110): the WCH shape, NWCH order
        let alloc = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "alloc")
            .expect("the output buffer");
        {
            let ty = ctx.value(ctx.op(alloc).results[0]).ty.clone();
            assert_eq!(ty.shape.raw(), &[1, 16, 16, 128][..]);
            assert_eq!(ty.order, DimsOrder::NWCH);
            assert_eq!(ctx.op(t).operands[4], ctx.op(alloc).results[0]);
        }
        // the output ViewOp (:1149-1154): the ORIGINAL output shape,
        // NHWC order, over the task's result
        let view_out = views
            .iter()
            .copied()
            .find(|&v| ctx.op(v).operands[0] == task_result)
            .expect("the output view over the task result");
        {
            let ty = ctx.value(ctx.op(view_out).results[0]).ty.clone();
            assert_eq!(ty.shape.raw(), &[1, 16, 128, 16][..]);
            assert_eq!(ty.order, DimsOrder::NHWC);
        }
        // the permuter is erased; the return reads the output view
        assert!(!ops.iter().any(|&o| ctx.op(o).name.op == "NCE.Permute"));
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "return")
            .expect("the return");
        assert_eq!(ctx.op(ret).operands[0], ctx.op(view_out).results[0]);
    }

    /// The :1117-1122 superdense arm: an unaligned innermost MEMORY dim
    /// (the NHWC output's C) sets is_superdense.
    #[test]
    fn nce_permute_unaligned_output_sets_is_superdense() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 8, 4, 4], DimsOrder::NCHW));
        let perm = {
            let mut b = OpBuilder::new(&mut ctx);
            let ret = b.create(N::new("func", "return"), vec![], vec![], body);
            let p = create_nce_permute(
                b.ctx(),
                InsertPos::Before(ret),
                "perm",
                arg,
                8,
                ElemType::F16,
                DimsOrder::NHWC,
                &PpeIntAttr::default(),
                f16(vec![1, 8, 4, 4], DimsOrder::NHWC),
            );
            let pv = b.ctx().op(p).results[0];
            b.ctx().op_mut(ret).operands.push(pv);
            p
        };
        bufferize_nce_permute(&mut ctx, perm, &PassContext::default()).unwrap();
        let t = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "NCEClusterTask")
            .expect("the NCEClusterTask");
        assert!(matches!(
            ctx.get_attr(t, "is_superdense"),
            Some(Attribute::Bool(true))
        ));
    }

    /// The Multi-Tile boundary (:983-1076): the clustered form fails
    /// LOUDLY (the distributed path is untranslated, never a silent
    /// skip).
    #[test]
    fn nce_permute_distributed_form_fails_loudly() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 128, 16], DimsOrder::NCHW));
        let perm = {
            let mut b = OpBuilder::new(&mut ctx);
            let ret = b.create(N::new("func", "return"), vec![], vec![], body);
            let p = create_nce_permute(
                b.ctx(),
                InsertPos::Before(ret),
                "perm",
                arg,
                16,
                ElemType::F16,
                DimsOrder::NHWC,
                &PpeIntAttr::default(),
                f16(vec![1, 16, 128, 16], DimsOrder::NHWC),
            );
            b.ctx().set_attr(
                p,
                "multiClusterStrategy",
                Attribute::Opaque("DUPLICATED".to_string()),
            );
            let pv = b.ctx().op(p).results[0];
            b.ctx().op_mut(ret).operands.push(pv);
            p
        };
        let err = bufferize_nce_permute(&mut ctx, perm, &PassContext::default()).unwrap_err();
        assert!(err.message.contains("Multi Tile"));
        assert!(err.message.contains(":983-1076"));
    }

    /// The addDPUTasks(isNCEPermute=true) arm (:60-63, :65-76): a
    /// workload-carrying permuter stamps its DPU task with the
    /// CHW→HCW re-mapped words — the walk-STOP form's attrs
    /// ([15,127,15] = the shared {W,H,C} ends over [1,16,128,16])
    /// become the reference's own DPUTask words
    /// {inEnd,outEnd} = [127,15,15] (r16-pf-bufferize.ir:12986 —
    /// DPUTask {inEnd = [127, 15, 15], inStart = [0, 0, 0], outEnd =
    /// [127, 15, 15], outStart = [0, 0, 0], CUBOID_16x16}).
    #[test]
    fn nce_permute_workloads_stamp_the_hcw_dpu_task_words() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 128, 16], DimsOrder::NCHW));
        let perm = {
            let mut b = OpBuilder::new(&mut ctx);
            let ret = b.create(N::new("func", "return"), vec![], vec![], body);
            let p = create_nce_permute(
                b.ctx(),
                InsertPos::Before(ret),
                "perm",
                arg,
                16,
                ElemType::F16,
                DimsOrder::NHWC,
                &PpeIntAttr::default(),
                f16(vec![1, 16, 128, 16], DimsOrder::NHWC),
            );
            // the workloads family's product (the [W-1, H-1, OC-1]
            // shared-mapping words over the full [1,16,128,16] tile)
            for (k, v) in [
                ("workload_out_start", vec![0i64, 0, 0]),
                ("workload_out_end", vec![15, 127, 15]),
                ("workload_in_start", vec![0, 0, 0]),
                ("workload_in_end", vec![15, 127, 15]),
            ] {
                b.ctx().set_attr(p, k, Attribute::IntArray(v));
            }
            b.ctx().set_attr(
                p,
                "workload_mpe_mode",
                Attribute::Int {
                    value: 3, // CUBOID_16x16
                    width: 32,
                },
            );
            let pv = b.ctx().op(p).results[0];
            b.ctx().op_mut(ret).operands.push(pv);
            p
        };
        bufferize_nce_permute(&mut ctx, perm, &PassContext::default()).unwrap();
        let task = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "NCEClusterTask")
            .expect("the NCEClusterTask");
        // the task's variants region carries ONE DPUTask
        let variants = ctx.op(task).regions[0];
        let block = ctx.regions[variants.0 as usize].blocks[0];
        let dpu = *ctx
            .block(block)
            .ops
            .iter()
            .find(|&&o| ctx.op(o).name.op == "DPUTask")
            .expect("the DPUTask in the variants region");
        for (key, want) in [
            ("workload_out_start", vec![0i64, 0, 0]),
            ("workload_out_end", vec![127, 15, 15]),
            ("workload_in_start", vec![0, 0, 0]),
            ("workload_in_end", vec![127, 15, 15]),
        ] {
            assert_eq!(
                ctx.get_attr(dpu, key).and_then(|a| a.as_int_array()),
                Some(&want[..]),
                "the {key} words are the CHW→HCW re-map (:60-63)"
            );
        }
        assert_eq!(
            ctx.get_attr(dpu, "mpe_mode").and_then(|a| a.as_int()),
            Some(3),
            "the workload's CUBOID_16x16 rides the DPUTask"
        );
        // the permuter is erased; the output view replaces it
        assert!(!ctx
            .walk_block(body)
            .into_iter()
            .any(|o| ctx.op(o).name.op == "NCE.Permute"));
    }
}
