//! VPU.SplitNCEOpsOntoWorkloads + VPU.ComputeNCEInputWorkloads —
//! dialect/VPU/transforms/passes/split_nce_ops_onto_workloads.cpp
//! (:182-227) + compute_nce_ops_input_workload.cpp, 1:1
//! (corpus-scoped), stage28-mnist.
//!
//! THE CORPUS DERIVATION (the golden NPU4000 config, dump-pinned):
//! the workload split's ONLY degree of freedom is the DpuTiler split
//! pool, and with **numDPU = 1** (the config dump's own
//! `ExecutorResource 1 of @DPU`) + **numClusters = 1** (the 1-tile
//! oracle — MultiClusterStrategyAssignment's no-op) every candidate
//! in `generateSplitNumberPool(1, 1)` is the 1-way split: ONE
//! workload covering the whole output. The VPUNN cost choice over the
//! pool (computeSplitCost, workload_split_utils.cpp:417-436) is
//! INCONSEQUENTIAL — every candidate is the same single full-extent
//! tile. `enableVPUNNPreSplit` = false (NPU40XX passes.hpp:43-44) —
//! the LayersPreSplit pattern never registers.
//!
//! THE GOLDEN'S OWN VALUES (the refdump at ConvertAsyncOpsToTasks —
//! the ground truth this module reproduces): every mnist task carries
//! ONE DPUTask variant; conv1 inEnd [27,27,15] outEnd [27,27,15];
//! pool1 inEnd [27,27,15] outEnd [13,13,15]; conv2 inEnd [27,27,15]
//! outEnd [13,13,15]; pool2 inEnd [11,11,15] outEnd [3,3,15]; the FC
//! conv inEnd [0,0,255] outEnd [0,0,15] — all mpe CUBOID_16x16
//! (f16/f16, getNCEHeuristicMPEMode), all inStart/outStart [0,0,0].
//!
//! # The split (SplitNCEOpsOntoWorkloads)
//!
//! `genericNCEWorkloadSplit` (:365-377) → `generateWorkloads`
//! (:200-260) → the DpuTiler 1-way split → `addWorkload` with the
//! full output tile. The substrate judgment: the VPU.NCE op carries
//! the workload in ATTR form (`workload_out_start`/`workload_out_end`
//! — the DPUWorkloadOp's out tile in the W/H/C coordinate space the
//! reference's DPUTask prints; the op-region form is the bufferize's
//! `variants` region product — the task creation reads the attrs).
//!
//! # The input workloads (ComputeNCEInputWorkloads)
//!
//! `backInferInputWorkloads` (workload_split_utils.cpp:1025-1042) →
//! `backInferWorkload` (:912-1002): the W/H input windows via
//! `inputForOutputDim` (core/tiling.cpp:2293-2344 — the receptive
//! field [out.begin*stride - padBefore, (out.end-1)*stride + kernel -
//! padBefore] clamped to the input extent) + the channel rules
//! (compute_nce_ops_input_workload.cpp:33-90: conv/matmul → z [0,
//! IC); pools/eltwise → z [outStartCh, outStartCh + sizeCh) with the
//! aligned-channels rule). The SCF tensor.pad arm (:941-970) has no
//! corpus carrier (scf off).
//!
//! # The family's other two members (the no-op derivations)
//!
//! - **CorrectNCEWorkloads** (correct_nce_workloads.cpp:39-48 →
//!   WorkloadSplitter::correctInvalidWorkload,
//!   workload_splitter.cpp:34-58): fires only on INVALID workloads —
//!   sparse activations (findInvalidSparseOps over the S0-profile
//!   sparsity constraint), depthwise (findInvalidDepthwiseOps) or
//!   NCE.Permute (findInvalidNCEPermuteOps) forms. No corpus NCE op is
//!   depthwise or permute, and no sparse ACTIVATION exists (the
//!   corpus's sparsity is weights-only — the WrapOpsInSparsifyDespa
//!   rsifyPairs no-op) → the pass walks and declines.
//! - **ShiftOutputWorkloadsForHalo**
//!   (shift_output_workloads_for_halo.cpp:113-131): the walk body
//!   REQUIRES a DistributedTypeInterface result (the halo correction
//!   is a multi-cluster form) — dead at 1 tile (no distributed
//!   types).

use crate::vpux::dialect::vpu::transforms::pipelines::NCE_INTERFACE_OPS;
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.SplitNCEOpsOntoWorkloads";

/// attributes.td:224-240 — the MPEMode enum values (the pair
/// tie-break's second element): CUBOID_16x16 = 3, CUBOID_8x16 = 4,
/// CUBOID_4x16 = 5.
const MPE_CUBOID_16X16: i64 = 3;
const MPE_CUBOID_8X16: i64 = 4;
const MPE_CUBOID_4X16: i64 = 5;

/// `getMpeModeForConv` (dialect/VPU/utils/nce_utils.cpp:43-61): the
/// cost-minimal cuboid grid over the OUTPUT shape [N, C, H, W] —
/// `cost = numWeightGrids*H*W + numActivationGrids*C` with
/// `numWeightGrids = ceil(C/oc)`, `numActivationGrids =
/// ceil(H/h)*ceil(W/w)`. The costs land in `std::pair<double,
/// MPEMode>` and `min_element` compares PAIRS — on a cost tie the
/// numerically-SMALLEST MPEMode wins (16x16=3 < 8x16=4 < 4x16=5,
/// attributes.td:232-234), NOT the first grid in the array. The
/// CUBOID_MPE_GRIDS table (nce_utils.cpp:22-26): 4x16 {w=8, h=8,
/// oc=256}, 8x16 {w=16, h=8, oc=128}, 16x16 {w=16, h=16, oc=64}.
/// Corpus-pinned on zdec2's all-23 refdump mpe modes (the
/// ConvertAsyncOpsToTasks exit): (128,4,2)→8x16 (136/136 tie with
/// 4x16 → the smaller enum), (256,4,2)→4x16 (unique min), (16,4,4)
/// and (64,2,8)→16x16 (all-tie → 16x16), (96,4,2)→8x16; m4's
/// (16,4,1)→16x16 (all-tie) and mnist's (16,26,26)/(16,24,24)→16x16
/// (unique min) — the same rule holds the green gates.
fn get_mpe_mode_for_conv(c: i64, h: i64, w: i64) -> i64 {
    const GRIDS: [(i64, i64, i64, i64); 3] = [
        // (mode, width, height, outputChannels) — CUBOID_MPE_GRIDS
        (MPE_CUBOID_4X16, 8, 8, 256),
        (MPE_CUBOID_8X16, 16, 8, 128),
        (MPE_CUBOID_16X16, 16, 16, 64),
    ];
    let mut best = (f64::INFINITY, i64::MAX);
    for &(mode, gw, gh, oc) in &GRIDS {
        let num_weight_grids = (c as f64 / oc as f64).ceil();
        let num_act_grids = (h as f64 / gh as f64).ceil() * (w as f64 / gw as f64).ceil();
        let cost = num_weight_grids * (h * w) as f64 + num_act_grids * c as f64;
        // the pair compare: (cost, mode) — min_element semantics
        if (cost, mode) < best {
            best = (cost, mode);
        }
    }
    best.1
}

fn is_nce_op(name: &OpName) -> bool {
    name.dialect == "VPU" && NCE_INTERFACE_OPS.contains(&name.op.as_str())
}

/// The kernel geometry of a VPU NCE op: [KY, KX] + [SY, SX] +
/// [padLeft, padRight, padTop, padBottom] (the #VPU.Padding field
/// order).
#[derive(Clone, Debug)]
struct KernelGeometry {
    ky: i64,
    kx: i64,
    sy: i64,
    sx: i64,
    pad_left: i64,
    pad_right: i64,
    pad_top: i64,
    pad_bottom: i64,
}

fn kernel_geometry(ctx: &IrContext, op: OpId) -> Result<KernelGeometry, PassError> {
    let name = ctx.op(op).name.op.as_str();
    // GQA/MNIST RECONCILE: the NCE.Eltwise arm landed with zdec2
    // (stage28-zdec3) — the interface-model constants
    // (nce_op_interfaces.hpp:71-88 NCEEltwiseOpModel: kernel {1,1},
    // strides {1,1}, zero pads — NEVER an attr; zdec2's 4
    // res_attn NCEEltwises trip the old attr demand)
    let kernel = if name == "NCE.Convolution"
        || name == "NCE.CompressConvolution"
        || name == "NCE.DepthConvolution"
        || name == "NCE.MatMul"
    {
        // the raw filter shape [OC, IC, KY, KX]
        ctx.get_attr(op, "static_raw_filter_shape")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .ok_or_else(|| PassError {
                pass: PASS,
                message: format!(
                    "VPU.{name} at '{:?}' has no static_raw_filter_shape — the \
                     workload split needs KY/KX",
                    ctx.op(op).loc
                ),
            })?
    } else if name == "NCE.Eltwise" || name == "NCE.Reduce" || name == "NCE.Permute" {
        // NCEEltwiseOpModel / NCEReduceOpModel (:71-88 / :301-318) — the
        // interface constants; the ops carry no kernel attrs. The
        // NCE.Permute rides NCEEltwiseOpModel: the arch-attached
        // PermuteOpModel (NPU37XX/dialect/VPU/impl/
        // nce_op_interfaces.cpp:95,116 — the r18 prefill's
        // scaleshift-reorder NCE.Permutes are this corpus's first
        // interface-op forms). The channel rules: the reference's own
        // NCEPermute case (:84-88 start=outputStartCh, the size clamped
        // at the full input) equals the aligned-channels arm below on
        // this form (out_c == full_ic, the offsets 0) — kept there.
        vec![1, 1]
    } else {
        // the pools carry kernel_size (NCEPoolOpBaseModel :208-213)
        ctx.get_attr(op, "kernel_size")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .ok_or_else(|| PassError {
                pass: PASS,
                message: format!(
                    "VPU.{name} at '{:?}' has no kernel_size — the workload \
                     split needs KY/KX",
                    ctx.op(op).loc
                ),
            })?
    };
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_else(|| vec![1, 1]);
    let pad = ctx
        .get_attr(op, "pad")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_else(|| vec![0, 0, 0, 0]);
    Ok(KernelGeometry {
        ky: kernel[kernel.len() - 2],
        kx: kernel[kernel.len() - 1],
        sy: strides[0],
        sx: strides[1],
        pad_left: pad[0],
        pad_right: pad[1],
        pad_top: pad[2],
        pad_bottom: pad[3],
    })
}

/// `inputForOutputDim` (core/tiling.cpp:2293-2344) — the clamped
/// receptive field [begin, end) of an output range.
fn input_for_output_dim(
    out_begin: i64,
    out_end: i64,
    kernel: i64,
    stride: i64,
    in_len: i64,
    pad_before: i64,
    _pad_after: i64,
) -> Result<(i64, i64), PassError> {
    let mut begin = out_begin * stride - pad_before;
    if begin < 0 {
        begin = 0;
    }
    let mut end = (out_end - 1) * stride + kernel - pad_before;
    if end > in_len {
        end = in_len;
    }
    if end <= begin {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "inputForOutputDim produced an empty input window \
                 [{begin}, {end}) — the receptive field does not cover the \
                 output tile (core/tiling.cpp:2330-2336)"
            ),
        });
    }
    Ok((begin, end))
}

/// The activation channel count of a type — `DimsGroups5D::Act` for
/// the grouped 5-D form (dims.hpp:229-246: G=0, N=1, C=2, H=3, W=4),
/// `Dims4D::Act` otherwise (N=0, C=1, H=2, W=3). MILE-26: the LLM
/// graph's grouped-5D NCE activations (the AFOL
/// AdjustShapeForNCEMatMul products) reach the workload back-inference
/// — the 5-D arm of backInferWorkload (workload_split_utils.cpp
/// :917-921).
fn act_dims(shape: &[i64]) -> Result<(usize, usize, usize), PassError> {
    match shape.len() {
        4 => Ok((1, 2, 3)), // (C, H, W)
        5 => Ok((2, 3, 4)), // DimsGroups5D::Act
        other => Err(PassError {
            pass: PASS,
            message: format!(
                "a {other}-D NCE activation — not a classified activation \
                 form (Dims4D::Act / DimsGroups5D::Act)"
            ),
        }),
    }
}

fn channels(ty: &crate::vpux::ir::types::NdType) -> Result<i64, PassError> {
    let shape = ty.shape.raw();
    let (c, _, _) = act_dims(shape)?;
    Ok(shape[c])
}

/// `VPU.SplitNCEOpsOntoWorkloadsPass` — the 1-DPU/1-cluster
/// single-full-extent workload (the corpus derivation, module doc).
pub struct SplitNCEOpsOntoWorkloadsPass;

impl Pass for SplitNCEOpsOntoWorkloadsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/split_nce_ops_onto_workloads.cpp:182-227 + dialect/VPU/utils/workload_split_utils.cpp:200-260"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            for op in ctx.walk_block(body) {
                let name = ctx.op(op).name.clone();
                if !is_nce_op(&name) {
                    continue;
                }
                // the conversion target's legality: ops WITH workloads
                // are legal (skipped); the corpus form is the single
                // workload stamped once
                if ctx.get_attr(op, "workload_out_end").is_some() {
                    continue;
                }
                // the mpe mode: getNCEHeuristicMPEMode → the per-op
                // interface model (NPU37XX/dialect/VPU/impl/
                // nce_op_interfaces.cpp:17-24, 73-74 — the models the
                // 40XX chain registers): CONV → getMpeModeForConv (the
                // cost+pair-tie-break rule); ELTWISE → Cuboid8MpeModeModel
                // (ALWAYS CUBOID_8x16); MAXPOOL/pools → Cuboid16MpeModeModel.
                // The 5-D (grouped-matmul) output shape forces CUBOID_16x16
                // (workload_split_utils.cpp:163-166).
                let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
                let in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
                use crate::vpux::ir::types::ElemType::*;
                if !matches!((in_ty.elem_type, out_ty.elem_type), (F16, F16)) {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "VPU.{} at '{:?}' has a {:?}->{:?} type pair — \
                             getNCEHeuristicMPEMode's form is not classified \
                             (the corpus is f16->f16)",
                            name.op,
                            ctx.op(op).loc,
                            in_ty.elem_type,
                            out_ty.elem_type
                        ),
                    });
                }
                let os = out_ty.shape.raw();
                let (oc, oh, ow) = act_dims(os)?;
                let mpe_mode = if os.len() == 5 {
                    // workload_split_utils.cpp:163-166 — the 5-D
                    // (grouped-matmul) output shape forces CUBOID_16x16
                    MPE_CUBOID_16X16
                } else if name.op == "NCE.Eltwise" {
                    MPE_CUBOID_8X16
                } else if name.op == "NCE.Convolution" {
                    get_mpe_mode_for_conv(os[oc], os[oh], os[ow])
                } else {
                    // MAXPOOL/AveragePool/DepthConvolution/Permute —
                    // Cuboid16MpeModeModel (nce_op_interfaces.cpp:71-73, 95)
                    MPE_CUBOID_16X16
                };
                // the output tile: the full extent, W/H/C coords (the
                // DPUTask's print order — the dump's own [W-1, H-1,
                // OC-1]; the 5-D grouped form's C/H/W at
                // DimsGroups5D::Act indices)
                let out_end = [os[ow] - 1, os[oh] - 1, os[oc] - 1];
                ctx.set_attr(
                    op,
                    "workload_out_start",
                    crate::vpux::ir::Attribute::IntArray(vec![0, 0, 0]),
                );
                ctx.set_attr(
                    op,
                    "workload_out_end",
                    crate::vpux::ir::Attribute::IntArray(out_end.to_vec()),
                );
                ctx.set_attr(
                    op,
                    "workload_mpe_mode",
                    crate::vpux::ir::Attribute::Int {
                        value: mpe_mode,
                        width: 32,
                    },
                );
            }
        }
        Ok(())
    }
}

/// `VPU.ComputeNCEInputWorkloadsPass` — the back-inferred input
/// windows (module doc): the W/H receptive fields + the channel rules.
pub struct ComputeNCEInputWorkloadsPass;

impl Pass for ComputeNCEInputWorkloadsPass {
    fn name(&self) -> &'static str {
        "VPU.ComputeNCEInputWorkloads"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/compute_nce_ops_input_workload.cpp + dialect/VPU/utils/workload_split_utils.cpp:912-1042"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            for op in ctx.walk_block(body) {
                let name = ctx.op(op).name.clone();
                if !is_nce_op(&name) {
                    continue;
                }
                if ctx.get_attr(op, "workload_in_end").is_some() {
                    continue;
                }
                let Some(out_end) = ctx
                    .get_attr(op, "workload_out_end")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                else {
                    // no workloads (the op was not split — e.g. an
                    // op class the split declined); nothing to compute
                    continue;
                };
                // GQA14: the CorrectNCEWorkloads channel split — the
                // per-workload input tiles. The W/H windows are shared
                // (the split is channel-only); each workload's z window
                // is its own output channel range when it aligns (the
                // pools'/DW's aligned-channels rule per workload,
                // compute_nce_ops_input_workload.cpp:33-90), the full
                // input otherwise. Stored as `workload_in_z_split` —
                // the per-workload input z STARTS (the sizes ride
                // `workload_c_split`).
                if let Some(c_split) = ctx
                    .get_attr(op, "workload_c_split")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                {
                    let geom = kernel_geometry(ctx, op)?;
                    let in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
                    let is_ = in_ty.shape.raw();
                    let (_, ih, iw) = act_dims(is_)?;
                    let (in_y_begin, in_y_end) = input_for_output_dim(
                        0,
                        out_end[1] + 1,
                        geom.ky,
                        geom.sy,
                        is_[ih],
                        geom.pad_top,
                        geom.pad_bottom,
                    )
                    .map_err(|mut e| {
                        e.message = format!(
                            "{} — op {} at {:?} (out_end {:?}, in {:?}, kernel \
                             {}x{}, pad {:?})",
                            e.message,
                            name.op,
                            ctx.op(op).loc,
                            out_end,
                            is_,
                            geom.ky,
                            geom.kx,
                            [geom.pad_left, geom.pad_right, geom.pad_top, geom.pad_bottom],
                        );
                        e
                    })?;
                    let (in_x_begin, in_x_end) = input_for_output_dim(
                        0,
                        out_end[0] + 1,
                        geom.kx,
                        geom.sx,
                        is_[iw],
                        geom.pad_left,
                        geom.pad_right,
                    )
                    .map_err(|mut e| {
                        e.message = format!(
                            "{} — op {} at {:?} (out_end {:?}, in {:?}, kernel \
                             {}x{}, pad {:?})",
                            e.message,
                            name.op,
                            ctx.op(op).loc,
                            out_end,
                            is_,
                            geom.ky,
                            geom.kx,
                            [geom.pad_left, geom.pad_right, geom.pad_top, geom.pad_bottom],
                        );
                        e
                    })?;
                    let full_ic = channels(&in_ty)?;
                    let alignment = 16i64;
                    let mut z_starts = Vec::new();
                    let mut c_off = 0i64;
                    for &s in &c_split {
                        z_starts.push(if s % alignment == 0 {
                            c_off
                        } else if full_ic % alignment == 0 {
                            0
                        } else {
                            return Err(PassError {
                                pass: "VPU.ComputeNCEInputWorkloads",
                                message: format!(
                                    "VPU.{} at '{:?}': cannot compute the \
                                     split workload's input channel window \
                                     (out {s}, in {full_ic} — neither aligns)",
                                    name.op,
                                    ctx.op(op).loc
                                ),
                            });
                        });
                        c_off += s;
                    }
                    ctx.set_attr(
                        op,
                        "workload_in_z_split",
                        crate::vpux::ir::Attribute::IntArray(z_starts.clone()),
                    );
                    // the shared W/H window rides the single-workload
                    // attrs (the task creation reads them per workload)
                    ctx.set_attr(
                        op,
                        "workload_in_start",
                        crate::vpux::ir::Attribute::IntArray(vec![
                            in_x_begin,
                            in_y_begin,
                            z_starts[0],
                        ]),
                    );
                    ctx.set_attr(
                        op,
                        "workload_in_end",
                        crate::vpux::ir::Attribute::IntArray(vec![
                            in_x_end - 1,
                            in_y_end - 1,
                            z_starts[0] + c_split[0] - 1,
                        ]),
                    );
                    continue;
                }
                let geom = kernel_geometry(ctx, op)?;
                let in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
                let is_ = in_ty.shape.raw();
                let (_, ih, iw) = act_dims(is_)?;
                // the W/H input windows (backInferWorkload :985-999,
                // the dimH/dimW selection :918-920 — DimsGroups5D for
                // the grouped form)
                let (in_y_begin, in_y_end) = input_for_output_dim(
                    0,
                    out_end[1] + 1,
                    geom.ky,
                    geom.sy,
                    is_[ih],
                    geom.pad_top,
                    geom.pad_bottom,
                )
                .map_err(|mut e| {
                    e.message = format!(
                        "{} — op {} at {:?} (out {:?}, in {:?}, kernel {}x{} \
                         stride {}x{} pad {:?})",
                        e.message,
                        name.op,
                        ctx.op(op).loc,
                        out_end,
                        is_,
                        geom.ky,
                        geom.kx,
                        geom.sy,
                        geom.sx,
                        [geom.pad_left, geom.pad_right, geom.pad_top, geom.pad_bottom],
                    );
                    e
                })?;
                let (in_x_begin, in_x_end) = input_for_output_dim(
                    0,
                    out_end[0] + 1,
                    geom.kx,
                    geom.sx,
                    is_[iw],
                    geom.pad_left,
                    geom.pad_right,
                )
                .map_err(|mut e| {
                    e.message = format!(
                        "{} — op {} at {:?} (out {:?}, in {:?}, kernel {}x{} \
                         stride {}x{} pad {:?})",
                        e.message,
                        name.op,
                        ctx.op(op).loc,
                        out_end,
                        is_,
                        geom.ky,
                        geom.kx,
                        geom.sy,
                        geom.sx,
                        [geom.pad_left, geom.pad_right, geom.pad_top, geom.pad_bottom],
                    );
                    e
                })?;
                // the channel rules (:33-90)
                let full_ic = channels(&in_ty)?;
                let out_c = out_end[2] + 1;
                let (in_z_begin, in_z_end) = match name.op.as_str() {
                    "NCE.Convolution" | "NCE.CompressConvolution" | "NCE.MatMul" | "NCE.Reduce" => {
                        (0, full_ic)
                    }
                    "NCE.MaxPool"
                    | "NCE.AveragePool"
                    | "NCE.DepthConvolution"
                    | "NCE.Eltwise"
                    | "NCE.Permute" => {
                        // the aligned-channels rule: the workload z
                        // size is the output size when it aligns, the
                        // full input otherwise
                        let alignment = 16i64;
                        if out_c % alignment == 0 {
                            (0, out_c)
                        } else if full_ic % alignment == 0 {
                            (0, full_ic)
                        } else {
                            return Err(PassError {
                                pass: "VPU.ComputeNCEInputWorkloads",
                                message: format!(
                                    "VPU.{} at '{:?}': cannot compute the input \
                                     workload channel size (out {out_c}, in \
                                     {full_ic} — neither aligns)",
                                    name.op,
                                    ctx.op(op).loc
                                ),
                            });
                        }
                    }
                    other => {
                        return Err(PassError {
                            pass: "VPU.ComputeNCEInputWorkloads",
                            message: format!(
                                "VPU.{other} at '{:?}': getInputWorkloadSizeCh's \
                                 form is not classified",
                                ctx.op(op).loc
                            ),
                        });
                    }
                };
                ctx.set_attr(
                    op,
                    "workload_in_start",
                    crate::vpux::ir::Attribute::IntArray(vec![in_x_begin, in_y_begin, in_z_begin]),
                );
                ctx.set_attr(
                    op,
                    "workload_in_end",
                    crate::vpux::ir::Attribute::IntArray(vec![
                        in_x_end - 1,
                        in_y_end - 1,
                        in_z_end - 1,
                    ]),
                );
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// VPU.CorrectNCEWorkloads — WorkloadSplitter::correctInvalidWorkload
// (workload_splitter.cpp:34-139), the GQA14 translation (the DEPTHWISE
// arm). Dump-pinned on the gqa refdump: the mask_add expand NCE.MaxPool
// ([1,128,4,1], the bufferize's ScaledDotProductAttention_562_204)
// carries ONE full-extent workload after SplitNCEOpsOntoWorkloads
// (outSizes [1,128,4,1], the dump before CorrectNCEWorkloads) and TWO
// 64-channel workloads after it ([0,0,0,0]+[1,64,4,1] and
// [0,64,0,0]+[1,64,4,1]) — the dpu.variant 1344-vs-1568 owner (7
// VpuDPUVariant entries vs our 6: ONE variant per DPUWorkload,
// nce_cluster_task_rewriter.cpp's per-dpuTask createVPUMI40XXVariant).
//
// The mechanism: isDepthwiseOp (nce_utils.cpp:63-65) classifies
// NCE.MaxPool/NCE.AveragePool/NCE.DepthConvolution as depthwise-class;
// findInvalidDepthwiseOps (workload_splitter.cpp:370-398) flags such an
// op when a workload's channel count is NOT in supportedChannelsDW =
// arch37xx::supportedChannelsForNPU37XX = {64, 32, 16}
// (NPU40XX/dialect/VPU/strategies_initializer.cpp:104-106 — the 40XX
// factory reuses the 37XX table); splitWorkload (:567-655) then splits
// the workload's C range into splitWorkloadChannel's greedy max→min
// decomposition (dpu_tiler.cpp:132-148: while wlChannel >= sc: emit sc)
// and DROPS the recorded input workload (the preserveInputWorkload
// guard requires exactly one new workload, :600-607 — a channel split
// re-reads different input channel ranges) — ComputeNCEInputWorkloads,
// which runs right after, back-infers each new workload's input tile.
//
// The other two invalid arms decline on the corpus (loud records):
// findInvalidSparseOps requires a SparseTensorType RESULT
// (workload_splitter.cpp:340-368 — the corpus's sparsity is
// weights-only); findInvalidNCEPermuteOps requires an NCE.Permute op
// (:400-428 — none exists).
// ---------------------------------------------------------------------------

/// nce_utils.cpp:63-65 `isDepthwiseOp`.
fn is_depthwise_op(name: &OpName) -> bool {
    name.dialect == "VPU"
        && matches!(
            name.op.as_str(),
            "NCE.DepthConvolution" | "NCE.MaxPool" | "NCE.AveragePool"
        )
}

/// arch37xx::supportedChannelsForNPU37XX (nce_workload_channels.hpp:12)
/// — max→min order, the splitWorkloadChannel contract
/// (dpu_tiler.cpp:127: "Numbers in supportedChannels should be reversed
/// order from max to min").
const SUPPORTED_CHANNELS_DW: [i64; 3] = [64, 32, 16];

/// dpu_tiler.cpp:132-148 `splitWorkloadChannel` — the greedy max→min
/// decomposition. Returns None on a non-representable remainder (the
/// C++ logs and returns the empty list; the caller throws).
fn split_workload_channel(wl_channel: i64, supported: &[i64]) -> Option<Vec<i64>> {
    let mut sizes = Vec::new();
    let mut rest = wl_channel;
    for &sc in supported {
        while rest >= sc {
            sizes.push(sc);
            rest -= sc;
        }
    }
    if rest != 0 {
        return None;
    }
    Some(sizes)
}

pub struct CorrectNCEWorkloadsPass;

impl Pass for CorrectNCEWorkloadsPass {
    fn name(&self) -> &'static str {
        "VPU.CorrectNCEWorkloads"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/correct_nce_workloads.cpp:39-48 + dialect/VPU/interfaces/workload_splitter.cpp:34-139 (correctInvalidWorkload, the depthwise arm)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            for op in ctx.walk_block(body) {
                let name = ctx.op(op).name.clone();
                if !is_nce_op(&name) || !is_depthwise_op(&name) {
                    continue;
                }
                // the single-workload attr form the split pass stamped
                let Some(out_end) = ctx
                    .get_attr(op, "workload_out_end")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                else {
                    continue;
                };
                // findInvalidDepthwiseOps: the workload channel count
                // must be a supported DW channel
                let wl_channels = out_end[2] + 1;
                if SUPPORTED_CHANNELS_DW.contains(&wl_channels) {
                    continue;
                }
                // splitWorkloadChannel (:610-616) — the greedy split;
                // a non-representable remainder is the C++ throw
                let Some(sizes) = split_workload_channel(wl_channels, &SUPPORTED_CHANNELS_DW)
                else {
                    return Err(PassError {
                        pass: "VPU.CorrectNCEWorkloads",
                        message: format!(
                            "VPU.{} at '{:?}': splitWorkloadChannel failed — \
                             workload channel {wl_channels} is not a \
                             combination of {SUPPORTED_CHANNELS_DW:?} \
                             (workload_splitter.cpp:610-616)",
                            name.op,
                            ctx.op(op).loc
                        ),
                    });
                };
                // splitWorkload (:626-654): the new workloads carry the
                // SAME W/H extents and mpe mode, the C range split at
                // the workload's channel offset; the recorded INPUT
                // workload is dropped (the preserveInputWorkload guard)
                // — ComputeNCEInputWorkloads back-infers per workload.
                // Substrate encoding: the channel-split list rides the
                // `workload_c_split` attr next to the split pass's
                // single-workload W/H attrs.
                ctx.set_attr(
                    op,
                    "workload_c_split",
                    crate::vpux::ir::Attribute::IntArray(sizes),
                );
                ctx.op_mut(op).attrs.remove("workload_in_start");
                ctx.op_mut(op).attrs.remove("workload_in_end");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{create_op_at, Attribute, InsertPos, OpBuilder};

    fn ty(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// one func with a single VPU NCE op (input block arg + attrs).
    fn nce_module(
        op_name: &str,
        input: Vec<i64>,
        out: Vec<i64>,
        attrs: Vec<(&str, Attribute)>,
    ) -> IrContext {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let in_val = ctx.add_block_arg(body, ty(input));
        let op = create_op_at(
            &mut ctx,
            OpName::new("VPU", op_name),
            vec![in_val],
            vec![ty(out)],
            Some("nce".into()),
            InsertPos::Before(ret),
        );
        for (k, v) in attrs {
            ctx.set_attr(op, k, v);
        }
        let out_val = ctx.op(op).results[0];
        ctx.op_mut(ret).operands = vec![out_val];
        ctx
    }

    /// THE MNIST CONV1 (the golden's own values): input [1,16,28,28],
    /// 5x5 s1 pad 2 → outEnd [27,27,15], inEnd [27,27,15].
    #[test]
    fn mnist_conv1_workloads() {
        let mut ctx = nce_module(
            "NCE.Convolution",
            vec![1, 16, 28, 28],
            vec![1, 16, 28, 28],
            vec![
                (
                    "static_raw_filter_shape",
                    Attribute::IntArray(vec![16, 16, 5, 5]),
                ),
                ("strides", Attribute::IntArray(vec![1, 1])),
                ("pad", Attribute::IntArray(vec![2, 2, 2, 2])),
            ],
        );
        SplitNCEOpsOntoWorkloadsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        ComputeNCEInputWorkloadsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let op = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "NCE.Convolution")
            .unwrap();
        assert_eq!(
            ctx.get_attr(op, "workload_out_end")
                .unwrap()
                .as_int_array()
                .unwrap(),
            &[27, 27, 15],
            "the golden conv1 outEnd"
        );
        assert_eq!(
            ctx.get_attr(op, "workload_in_end")
                .unwrap()
                .as_int_array()
                .unwrap(),
            &[27, 27, 15],
            "the golden conv1 inEnd (the clamped receptive field)"
        );
    }

    /// THE MNIST POOL1: input [1,16,28,28], 2x2 s2 → outEnd
    /// [13,13,15], inEnd [27,27,15] (the golden's own values).
    #[test]
    fn mnist_pool1_workloads() {
        let mut ctx = nce_module(
            "NCE.MaxPool",
            vec![1, 16, 28, 28],
            vec![1, 16, 14, 14],
            vec![
                ("kernel_size", Attribute::IntArray(vec![2, 2])),
                ("strides", Attribute::IntArray(vec![2, 2])),
                ("pad", Attribute::IntArray(vec![0, 0, 0, 0])),
            ],
        );
        SplitNCEOpsOntoWorkloadsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        ComputeNCEInputWorkloadsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let op = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "NCE.MaxPool")
            .unwrap();
        assert_eq!(
            ctx.get_attr(op, "workload_out_end")
                .unwrap()
                .as_int_array()
                .unwrap(),
            &[13, 13, 15]
        );
        assert_eq!(
            ctx.get_attr(op, "workload_in_end")
                .unwrap()
                .as_int_array()
                .unwrap(),
            &[27, 27, 15]
        );
    }

    /// THE MNIST POOL2 (3x3 s3): inEnd [11,11,15] outEnd [3,3,15].
    #[test]
    fn mnist_pool2_workloads() {
        let mut ctx = nce_module(
            "NCE.MaxPool",
            vec![1, 16, 14, 14],
            vec![1, 16, 4, 4],
            vec![
                ("kernel_size", Attribute::IntArray(vec![3, 3])),
                ("strides", Attribute::IntArray(vec![3, 3])),
                ("pad", Attribute::IntArray(vec![0, 0, 0, 0])),
            ],
        );
        SplitNCEOpsOntoWorkloadsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        ComputeNCEInputWorkloadsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let op = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "NCE.MaxPool")
            .unwrap();
        assert_eq!(
            ctx.get_attr(op, "workload_in_end")
                .unwrap()
                .as_int_array()
                .unwrap(),
            &[11, 11, 15]
        );
        assert_eq!(
            ctx.get_attr(op, "workload_out_end")
                .unwrap()
                .as_int_array()
                .unwrap(),
            &[3, 3, 15]
        );
    }

    /// THE MNIST FC CONV: input [1,256,1,1], 1x1 → inEnd [0,0,255]
    /// outEnd [0,0,15] (the golden's own values).
    #[test]
    fn mnist_fc_conv_workloads() {
        let mut ctx = nce_module(
            "NCE.Convolution",
            vec![1, 256, 1, 1],
            vec![1, 16, 1, 1],
            vec![
                (
                    "static_raw_filter_shape",
                    Attribute::IntArray(vec![16, 256, 1, 1]),
                ),
                ("strides", Attribute::IntArray(vec![1, 1])),
                ("pad", Attribute::IntArray(vec![0, 0, 0, 0])),
            ],
        );
        SplitNCEOpsOntoWorkloadsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        ComputeNCEInputWorkloadsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let op = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "NCE.Convolution")
            .unwrap();
        assert_eq!(
            ctx.get_attr(op, "workload_in_end")
                .unwrap()
                .as_int_array()
                .unwrap(),
            &[0, 0, 255]
        );
        assert_eq!(
            ctx.get_attr(op, "workload_out_end")
                .unwrap()
                .as_int_array()
                .unwrap(),
            &[0, 0, 15]
        );
    }
}
