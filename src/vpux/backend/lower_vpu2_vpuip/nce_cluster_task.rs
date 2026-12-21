//! bufferize_vpu_nce_ops_interface.cpp (1070 l), 1:1 for the corpus
//! NCE set: VPU.NCEConvolutionOp (:446-516), VPU.NCEMaxPoolOp
//! (:522-576), VPU.NCEEltwiseOp (:777-832) — the three members the
//! corpus chain reaches (the oracle's m4 entry blocks on
//! VPU.NCE.Convolution at '.as_fc.as_convolution'; mnist-12 carries
//! VPU.NCE.MaxPool; zdec2's Adds convert to VPU.NCE.Eltwise under the
//! aligned form). The remaining overloads (NCEAverageOp, NCEDepthConv,
//! NCE.Interpolate, NCE.Reduce, NCE.CompressConvolution, NCE.Permute) are
//! loud below — no corpus path reaches them.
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
//! - `addDPUTasks` (:36-124): one DPUTaskOp per DPUWorkloadOp in the
//!   op's `workloads` region, with the W/H/C out-start/end mapping
//!   (:99-117 — "as soon as we need workload_x, workload_y,
//!   workload_z coords"). THE NAMED GAP: the substrate's VPU.NCE ops
//!   carry NO workloads region (the NCEWorkloadsPipeline member —
//!   WorkloadsForNCEOps — is untranslated), so ZERO DPU tasks are
//!   created on the corpus today. The golden m4 carries exactly 1 DPU
//!   task (task.dpu.variant 224 B); the re-entry is that pipeline
//!   member (the parallel DPU-composition work feeds the task
//!   body). The WtOffsetBuilder (:42, weight_table_offset_utils) is
//!   part of the same gap.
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
//! Any other operand count fails LOUDLY with the layout contract
//! named (a scale/bias/zp operand would mean the new weight-table
//! format — not the golden config).

use crate::vpux::ir::types::NdType;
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
/// judgment above); `task_type` is the NCETaskType enum value.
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
    // the W/H/C out-start/end mapping (:99-117) and the mpe mode.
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
        output_ty,
    );
    assert_no_workloads(ctx, op)?;
    replace_with_task(ctx, op, task);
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
        create_nce_convolution, create_nce_eltwise, create_nce_max_pool, EltwiseType, PpeIntAttr,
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
        let _ = run_args;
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
}
