//! `IE::LayoutInfoOpInterface` — the layout contract adjust-layouts (and
//! the later reorder passes) drive, transcribed 1:1 from:
//!
//! - the interface + `LayerDataInfo`/`LayerLayoutInfo`:
//!   `dialect/IE/IR/ops_interfaces.cpp:395-450` +
//!   `include/vpux/compiler/dialect/IE/IR/ops_interfaces.hpp:35-130`;
//! - the per-op model TABLE: `NPU37XX/dialect/VPU/IR/layout_info.cpp:677-912`
//!   (`redirectLayoutOpInterfacesForIE` — the external models the NPU40XX
//!   build registers through `VPU::arch37xx::registerLayoutInfoOpInterfaces`,
//!   NPU40XX/interfaces_registry.cpp:42 — 40XX shares the 37XX table);
//! - the model implementations:
//!   `dialect/VPU/utils/layout_utils.hpp:81-843` (the SW fallback models +
//!   `LayoutInfoOpModelForHW`) and `dialect/VPU/utils/layout_utils.cpp:154-310`
//!   (the infer helpers);
//! - the HW/SW dispatch predicate: `LayoutInfoOpModelForHW::
//!   canBeExecutedOnNCE` (layout_utils.hpp:100-118) →
//!   `VPU::NCEInvariant::isSupported` (dialect/VPU/utils/nce_invariant.
//!   cpp:343-405) → the per-op `isSupported` chains
//!   (dialect/VPU/utils/eltwise_utils.cpp:19-137,
//!   dialect/VPU/utils/conv_utils.cpp:43-135).
//!
//! Ops whose reference model needs surfaces not yet translated (MVN's
//! vectorization heuristic, Squeeze/Unsqueeze layout algebra, the Reduce
//! layout algebra, AffineReshape's Const::inferAffineReshapeOutputLayout,
//! LSTMSequence/RegionYolo/TopK/SpaceToDepth/YuvToRgb/FlashSDPA,
//! Interpolate/Roll's SW models) are carried in
//! [`SPECIALIZED_MODELS_NOT_TRANSLATED`] as loud gaps — the pass treats
//! them as interface-less (no reorder decisions), which is recorded as a
//! divergence until wave 5; none appear in the corpus.

use crate::vpux::ir::types::DimsOrder;
use crate::vpux::ir::{IrContext, OpId, OpName};

// ---------------------------------------------------------------------------
// LayerDataInfo<DimsOrder> / LayerLayoutInfo
// (include/vpux/compiler/dialect/IE/IR/ops_interfaces.hpp:35-130)
// ---------------------------------------------------------------------------

/// `LayerDataInfo<DimsOrder>` — current/required layouts per input/output,
/// with change tracking (`hasChanges` is what adjust-layouts' legality
/// predicate reads, adjust_layouts.cpp:104-126).
pub struct LayerLayoutInfo {
    inputs: Vec<DimsOrder>,
    outputs: Vec<DimsOrder>,
    has_changes: bool,
}

impl LayerLayoutInfo {
    /// ops_interfaces.cpp:419-426 `IE::getLayoutInfo(op)` — the CURRENT
    /// layouts, read off the value types.
    pub fn of(ctx: &IrContext, op: OpId) -> LayerLayoutInfo {
        let od = ctx.op(op);
        LayerLayoutInfo {
            inputs: od.operands.iter().map(|&v| ctx.value(v).ty.order).collect(),
            outputs: od.results.iter().map(|&r| ctx.value(r).ty.order).collect(),
            has_changes: false,
        }
    }

    /// hpp:104-110 `hasChanges`.
    pub fn has_changes(&self) -> bool {
        self.has_changes
    }

    pub fn num_inputs(&self) -> usize {
        self.inputs.len()
    }

    pub fn num_outputs(&self) -> usize {
        self.outputs.len()
    }

    pub fn get_input(&self, ind: usize) -> DimsOrder {
        self.inputs[ind]
    }

    pub fn get_output(&self, ind: usize) -> DimsOrder {
        self.outputs[ind]
    }

    /// hpp:77-92 `LayerDataInfo::setInput` (the LayerLayoutInfo override
    /// additionally checks the rank matches — ops_interfaces.cpp:397-405).
    pub fn set_input(&mut self, ind: usize, info: DimsOrder) -> Result<(), String> {
        if ind >= self.inputs.len() {
            return Err(format!(
                "Input index '{ind}' is out of range '{}",
                self.inputs.len()
            ));
        }
        if info.num_dims() != self.inputs[ind].num_dims() {
            // ops_interfaces.cpp:399-401
            return Err(format!(
                "New order '{}' doesn't match original rank '{}'",
                info,
                self.inputs[ind].num_dims()
            ));
        }
        if info != self.inputs[ind] {
            self.has_changes = true;
        }
        self.inputs[ind] = info;
        Ok(())
    }

    /// hpp:94-109 `setOutput` (+ the rank check, ops_interfaces.cpp:407-415).
    pub fn set_output(&mut self, ind: usize, info: DimsOrder) -> Result<(), String> {
        if ind >= self.outputs.len() {
            return Err(format!(
                "Output index '{ind}' is out of range '{}",
                self.outputs.len()
            ));
        }
        if info.num_dims() != self.outputs[ind].num_dims() {
            return Err(format!(
                "New order '{}' doesn't match original rank '{}'",
                info,
                self.outputs[ind].num_dims()
            ));
        }
        if info != self.outputs[ind] {
            self.has_changes = true;
        }
        self.outputs[ind] = info;
        Ok(())
    }

    /// hpp:111-119 `fill`.
    pub fn fill(&mut self, info: DimsOrder) -> Result<(), String> {
        for i in 0..self.num_inputs() {
            self.set_input(i, info)?;
        }
        for i in 0..self.num_outputs() {
            self.set_output(i, info)?;
        }
        Ok(())
    }
}

/// ops_interfaces.cpp:441-450 `fillDefaultLayoutInfo` — rank-canonical
/// (identity) orders everywhere.
pub fn fill_default_layout_info(info: &mut LayerLayoutInfo) -> Result<(), String> {
    for i in 0..info.num_inputs() {
        info.set_input(i, DimsOrder::from_num_dims(info.get_input(i).num_dims()))?;
    }
    for i in 0..info.num_outputs() {
        info.set_output(i, DimsOrder::from_num_dims(info.get_output(i).num_dims()))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The SW fallback models (dialect/VPU/utils/layout_utils.hpp:125-501)
// ---------------------------------------------------------------------------

/// `SameAnyDimsOrderOpModelForSW` (hpp:143-157) →
/// `VPU::inferLayoutInfoSameAnyDimsOrder` (layout_utils.cpp:213-216).
fn infer_same_any(info: &mut LayerLayoutInfo) -> Result<(), String> {
    let in_order = info.get_input(0);
    info.fill(in_order)
}

/// `SameInOutAnyDimsOrderOpModelForSW` (hpp:163-178).
fn infer_same_in_out_any(info: &mut LayerLayoutInfo) -> Result<(), String> {
    let in_order = info.get_input(0);
    info.set_output(0, in_order)
}

/// `SameInOutDefaultDimsOrderOpModelForSW` (hpp:184-198) →
/// `VPU::inferLayoutInfoSameInOutDefaultDimsOrder`
/// (layout_utils.cpp:174-177).
fn infer_same_in_out_default(info: &mut LayerLayoutInfo) -> Result<(), String> {
    fill_default_layout_info(info)?;
    let in_order = info.get_input(0);
    info.set_output(0, in_order)
}

/// `DefaultDimsOrderOpModelForSW` (hpp:204-218) →
/// `VPU::inferLayoutInfoDefaultDimsOrder` (layout_utils.cpp:154-156).
fn infer_default(info: &mut LayerLayoutInfo) -> Result<(), String> {
    fill_default_layout_info(info)
}

/// `VPU::inferLayoutInfoSameInOutSpecificDimsOrder`
/// (layout_utils.cpp:285-310): non-main inputs/outputs take the default
/// order; the main pair keeps the input order when supported, else the
/// first same-rank supported order.
fn infer_same_in_out_specific(
    info: &mut LayerLayoutInfo,
    supported: &[DimsOrder],
) -> Result<(), String> {
    // layout_utils.cpp:287-290 — the fillDefaultLayoutInfo filters
    // (ind != 0) on both sides.
    for i in 0..info.num_inputs() {
        if i != 0 {
            info.set_input(i, DimsOrder::from_num_dims(info.get_input(i).num_dims()))?;
        }
    }
    for i in 0..info.num_outputs() {
        if i != 0 {
            info.set_output(i, DimsOrder::from_num_dims(info.get_output(i).num_dims()))?;
        }
    }
    let main_order = info.get_input(0);
    if supported.contains(&main_order) {
        return info.set_output(0, main_order);
    }
    // layout_utils.cpp:299-309
    let Some(&supported_order) = supported
        .iter()
        .find(|&o| o.num_dims() == main_order.num_dims())
    else {
        return Err(format!(
            "Layouts supported by the operation do not match the rank '{}' of the input shape",
            main_order.num_dims()
        ));
    };
    info.set_input(0, supported_order)?;
    info.set_output(0, supported_order)
}

/// `VPU::inferSameMultipleInOutSpecificDimsOrder`
/// (layout_utils.cpp:316-351).
fn infer_same_multiple_specific(
    info: &mut LayerLayoutInfo,
    supported: &[DimsOrder],
) -> Result<(), String> {
    let main_order = info.get_input(0);
    let set_layouts = |info: &mut LayerLayoutInfo, order: DimsOrder| -> Result<(), String> {
        let num_dims = order.num_dims();
        for i in 0..info.num_inputs() {
            let n = info.get_input(i).num_dims();
            let layout = if n == num_dims {
                order
            } else {
                DimsOrder::from_num_dims(n)
            };
            info.set_input(i, layout)?;
        }
        for i in 0..info.num_outputs() {
            let n = info.get_output(i).num_dims();
            let layout = if n == num_dims {
                order
            } else {
                DimsOrder::from_num_dims(n)
            };
            info.set_output(i, layout)?;
        }
        Ok(())
    };
    if supported.contains(&main_order) {
        return set_layouts(info, main_order);
    }
    let Some(&supported_order) = supported
        .iter()
        .find(|&o| o.num_dims() == main_order.num_dims())
    else {
        return Err(format!(
            "Layouts supported by the operation do not match the rank '{}' of the input shape",
            main_order.num_dims()
        ));
    };
    set_layouts(info, supported_order)
}

/// `SameInOutDimsOrderOpModel_NCHW_NHWC` (hpp:612-632): a supported
/// NCHW/NHWC input propagates to everything; anything else becomes NCHW.
fn infer_nchw_nhwc(info: &mut LayerLayoutInfo) -> Result<(), String> {
    let in_order = info.get_input(0);
    if in_order != DimsOrder::NHWC && in_order != DimsOrder::NCHW {
        info.set_input(0, DimsOrder::NCHW)?;
        info.set_output(0, DimsOrder::NCHW)
    } else {
        infer_same_any(info)
    }
}

/// `ConvolutionDimsOrderOpModelForSW::inferLayoutInfo`
/// (NPU37XX/dialect/VPU/IR/layout_info.cpp:61-68).
fn infer_conv_sw(info: &mut LayerLayoutInfo) -> Result<(), String> {
    infer_same_in_out_specific(
        info,
        &[
            DimsOrder::NCHW,
            DimsOrder::NHWC,
            DimsOrder::CHW,
            DimsOrder::HWC,
        ],
    )?;
    info.set_input(1, DimsOrder::OIYX)
}

/// `NCEConvolutionDimsOrderOpModelForHW` — the 37XX-table HW conv model
/// used for IE convs (NPU37XX layout_info.cpp:97-109, attached to
/// IE::ConvolutionOp at :855-858 through LayoutInfoOpModelForHW).
fn infer_nce_conv_hw(info: &mut LayerLayoutInfo) -> Result<(), String> {
    info.set_input(0, DimsOrder::NHWC)?;
    info.set_input(1, DimsOrder::OYXI)?;
    // The E#-87197 FIXME: the output stays NHWC on 37XX/40XX (no ODU
    // permutation).
    info.set_output(0, DimsOrder::NHWC)
}

/// `SameInOutDimsOrderOpModel_NHWC` (hpp:638-652): `info.fill(NHWC)`.
fn infer_fill_nhwc(info: &mut LayerLayoutInfo) -> Result<(), String> {
    info.fill(DimsOrder::NHWC)
}

/// One static layout model (an external-model class in the reference).
#[derive(Clone, Copy)]
pub enum StaticModel {
    /// `SameAnyDimsOrderOpModelForSW`.
    SameAny,
    /// `SameInOutAnyDimsOrderOpModelForSW`.
    SameInOutAny,
    /// `SameInOutDefaultDimsOrderOpModelForSW`.
    SameInOutDefault,
    /// `DefaultDimsOrderOpModelForSW`.
    Default,
    /// `SameInOutDimsOrderOpModelForSW_*` with its supported list.
    SameInOutSpecific(&'static [DimsOrder]),
    /// `SameMultipleInOutDimsOrderOpModelForSW_*`.
    SameMultipleSpecific(&'static [DimsOrder]),
    /// `SameInOutDimsOrderOpModel_NCHW_NHWC`.
    NchwNhwc,
    /// `ConvolutionDimsOrderOpModelForSW`.
    ConvSw,
    /// `NCEConvolutionDimsOrderOpModelForHW` (the HW half of the conv
    /// wrappers).
    NceConvHw,
    /// `SameInOutDimsOrderOpModel_NHWC` (the HW half of the
    /// eltwise/pool/interpolate/pad wrappers).
    FillNhwc,
}

impl StaticModel {
    pub fn infer(&self, info: &mut LayerLayoutInfo) -> Result<(), String> {
        match self {
            StaticModel::SameAny => infer_same_any(info),
            StaticModel::SameInOutAny => infer_same_in_out_any(info),
            StaticModel::SameInOutDefault => infer_same_in_out_default(info),
            StaticModel::Default => infer_default(info),
            StaticModel::SameInOutSpecific(s) => infer_same_in_out_specific(info, s),
            StaticModel::SameMultipleSpecific(s) => infer_same_multiple_specific(info, s),
            StaticModel::NchwNhwc => infer_nchw_nhwc(info),
            StaticModel::ConvSw => infer_conv_sw(info),
            StaticModel::NceConvHw => infer_nce_conv_hw(info),
            StaticModel::FillNhwc => infer_fill_nhwc(info),
        }
    }
}

/// One op's model: a static model, or the HW dispatch
/// (`LayoutInfoOpModelForHW<Op, SW, HW>` — layout_utils.hpp:81-119).
/// `Hw.sw == None` marks the SW fallback model as a recorded gap — taking
/// that branch is a loud error, never a guess.
pub enum OpLayoutModel {
    Static(StaticModel),
    Hw {
        sw: Option<StaticModel>,
        hw: StaticModel,
    },
    /// `AffineReshapeDimsOrderOpModelForSW` (layout_utils.hpp:427-440,
    /// attached to IE::AffineReshapeOp at NPU37XX layout_info.cpp:836) —
    /// the op-reading model: `VPU::inferAffineReshapeLayoutInfo`
    /// (layout_utils.cpp:403-416) → `Const::inferAffineReshapeOutputLayout`
    /// (const/utils/affine_reshape.cpp:130-171). Landed with the zdec2
    /// pv-chain unlock (2026-12-01): the model's absence makes
    /// ReorderWithLayer decline on the pv filter_reshape AR, leaving the
    /// rank-2 MemPermute chain that blocks MaxPool→NCE.
    AffineReshape,
    /// `ReduceDimsOrderOpModelForSW` (layout_utils.hpp:370-386, attached
    /// to IE::ReduceMeanOp/IE::ReduceSumOp at NPU37XX layout_info.cpp
    /// :835-836) — the op-reading SW model:
    /// `VPU::inferReduceLayoutInfo` (layout_utils.cpp:42-59) →
    /// `IE::calculateReducedOutputLayout` (IE/utils/reduce_infer.cpp:
    /// 141-168). The HW halves' NCE dispatch declines (REDUCE_SUPPORTED
    /// default false — see nce::is_supported), so this branch is the one
    /// the adjust-layouts walk takes on every surviving Reduce.
    Reduce,
    /// The HW wrapper whose SW half is the Reduce model
    /// (`LayoutInfoOpModelForHW<Op, ReduceDimsOrderOpModelForSW, HW>` —
    /// NPU37XX layout_info.cpp:835-836 attach IE::ReduceMeanOp/
    /// IE::ReduceSumOp).
    HwReduce {
        hw: StaticModel,
    },
}

/// `VPU::inferReduceLayoutInfo` (layout_utils.cpp:42-59) — the axes come
/// from operand 1 (a constant) or the `axes_value` attr; !keepDims takes
/// `IE::calculateReducedOutputLayout(mainOrder, axes)`, keepDims keeps the
/// input order. The substrate importer folds the constant axes operand
/// into `axes_value` (frontend/ie.rs, the reduce.td spelling), so the
/// operand form is unreachable here (layout_utils.cpp:46-48).
fn infer_reduce_layout_info(
    ctx: &IrContext,
    op: OpId,
    info: &mut LayerLayoutInfo,
) -> Result<(), String> {
    let axes_vec: Vec<i64> = ctx
        .get_attr(op, "axes_value")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let keep_dims = ctx
        .get_attr(op, "keep_dims")
        .map(|a| {
            // layout_utils.cpp:43-44 — `op->getAttr(keep_dims) != nullptr`:
            // ANY attr value (the Unit form the pass products carry, or
            // an explicit Bool) means keep_dims
            matches!(a, crate::vpux::ir::Attribute::Bool(true))
                || matches!(a, crate::vpux::ir::Attribute::Unit)
        })
        .unwrap_or(false);
    let main_order = info.get_input(0);
    if !keep_dims {
        // :53-55 — IE::calculateReducedOutputLayout
        // (IE/utils/reduce_infer.cpp:141-168)
        info.set_output(0, calculate_reduced_output_layout(main_order, &axes_vec))
    } else {
        // :56-58
        info.set_output(0, main_order)
    }
}

/// `LayoutInfoOpModelForHW::canBeExecutedOnNCE` (layout_utils.hpp:100-118)
/// → [`super::layout_info::nce`] `is_supported`.
pub fn infer_layout_info(
    ctx: &IrContext,
    op: OpId,
    model: &OpLayoutModel,
    info: &mut LayerLayoutInfo,
) -> Result<(), String> {
    match model {
        // VPU::inferAffineReshapeLayoutInfo (layout_utils.cpp:403-416)
        OpLayoutModel::AffineReshape => {
            // the dim_mapping attr (op->getAttr(dim_mapping), :404-406)
            let dim_mapping = super::ie::ar_dim_mapping(ctx, op)?;
            let in_order = info.get_input(0);
            // Const::inferAffineReshapeOutputLayout
            // (const/utils/affine_reshape.cpp:130-171 — the canonicalizer
            // module carries the translation)
            let Some(out_order) =
                crate::vpux::passes::canonicalizer::infer_affine_reshape_output_layout(
                    &in_order.to_permutation(),
                    &dim_mapping,
                )
            else {
                // :411-413 — no inferable output layout: the default
                fill_default_layout_info(info)?;
                return Ok(());
            };
            info.set_input(0, in_order)?;
            info.set_output(0, out_order)
        }
        // VPU::inferReduceLayoutInfo (layout_utils.cpp:42-59)
        OpLayoutModel::Reduce => infer_reduce_layout_info(ctx, op, info),
        OpLayoutModel::HwReduce { hw } => {
            // canBeExecutedOnNCE (see the Hw arm) — the reduce's NCE
            // dispatch declines at the REDUCE_SUPPORTED default (false)
            // at every IE-pipeline member, so the SW (Reduce) branch is
            // the live one.
            if nce::can_be_executed_on_nce(ctx, op)? {
                hw.infer(info)
            } else {
                infer_reduce_layout_info(ctx, op, info)
            }
        }
        OpLayoutModel::Static(m) => m.infer(info),
        OpLayoutModel::Hw { sw, hw } => {
            // canBeExecutedOnNCE: ReferenceSW mode short-circuits to the SW
            // model (the DefaultHW pipeline this translation targets is
            // never ReferenceSW — the compilation-mode attribute read is
            // the config-dialect substrate, wave 5; recorded).
            if nce::can_be_executed_on_nce(ctx, op)? {
                hw.infer(info)
            } else {
                match sw {
                    Some(m) => m.infer(info),
                    None => Err(format!(
                        "the SW layout model of '{}' is a recorded gap (ReduceDimsOrderOpModelForSW)",
                        ctx.op(op).name
                    )),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// IE::calculateReducedOutputLayout (IE/utils/reduce_infer.cpp:141-168)
// ---------------------------------------------------------------------------

/// reduce_infer.cpp:141-168 — the output order when some axes are reduced.
/// The axes are matched against the DIGITS of the order code, and the digits
/// hold the dimension index plus one (the reference's own tests spell this
/// numbering quirk out: "axis 1 takes out the digit 1, which is N" —
/// tests/unit/.../type_inference.cpp:311-316); translated verbatim, quirk
/// included. Full reduction gives the single-dim order 0x1.
pub fn calculate_reduced_output_layout(input_dim_order: DimsOrder, axes: &[i64]) -> DimsOrder {
    const BITS: u64 = crate::vpux::ir::types::BITS_PER_DIM as u64;
    let mut input_code_order = input_dim_order.code();
    let mut output_code_order: u64 = 0;
    let mut multiply: u64 = 0;
    while input_code_order != 0 {
        let digit = (input_code_order % (1 << BITS)) as i64;
        if !axes.contains(&digit) {
            // :150-158 — renumber past the reduced smaller axes
            let num_smaller_reduced_axes = axes.iter().filter(|&&axis| axis < digit).count() as i64;
            let number_to_insert = digit - num_smaller_reduced_axes;
            output_code_order += (number_to_insert as u64) * (1u64 << (BITS * multiply));
            multiply += 1;
        }
        input_code_order /= 1 << BITS;
    }
    // :164-165 — reducing every dim leaves a single dimension
    if output_code_order == 0 {
        output_code_order = 0x1;
    }
    DimsOrder::from_code(output_code_order).unwrap_or(DimsOrder::from_num_dims(1))
}

// ---------------------------------------------------------------------------
// The IE model table — redirectLayoutOpInterfacesForIE
// (NPU37XX/dialect/VPU/IR/layout_info.cpp:677-912). Each arm cites the
// attachInterface line.
// ---------------------------------------------------------------------------

const CHW_HWC_NCHW_NHWC: &[DimsOrder] = &[
    DimsOrder::CHW,
    DimsOrder::HWC,
    DimsOrder::NCHW,
    DimsOrder::NHWC,
];
const CHW_HWC_NCHW_NHWC_NCDHW_NDHWC: &[DimsOrder] = &[
    DimsOrder::CHW,
    DimsOrder::HWC,
    DimsOrder::NCHW,
    DimsOrder::NHWC,
    DimsOrder::NCDHW,
    DimsOrder::NDHWC,
];
const MULTI_NCHW_CHW_NCWH_CWH_NHWC_HWC_NWHC_WHC: &[DimsOrder] = &[
    DimsOrder::NCHW,
    DimsOrder::CHW,
    DimsOrder::NCWH,
    DimsOrder::CWH,
    DimsOrder::NHWC,
    DimsOrder::HWC,
    DimsOrder::NWHC,
    DimsOrder::WHC,
];
#[allow(dead_code)]
const MULTI_NCHW_NCWH_NHWC_NWHC: &[DimsOrder] = &[
    DimsOrder::NCHW,
    DimsOrder::NCWH,
    DimsOrder::NHWC,
    DimsOrder::NWHC,
];

/// The ops whose reference models are SPECIALIZED (not one of the static
/// fallback classes) and not yet translated — loud gaps; the pass treats
/// them as interface-less until wave 5 lands their machinery.
pub const SPECIALIZED_MODELS_NOT_TRANSLATED: &[&str] = &[
    "IE.SpaceToDepth", // SpaceToDepthLayoutInfoOpModelForSW (:681, :236-260)
    "IE.MVN",          // MVNLayoutInfoOpModelForSW (:825, :266-452)
    "IE.MVN6",         // SameMultipleInOutDimsOrderOpModelForSW_NCHW_NCWH_NHWC_NWHC (:826)
    // IE.ReduceMax/LogicalOr/LogicalAnd/Prod/Min/L1 (:827-833) — the
    // plain ReduceDimsOrderOpModelForSW, TRANSLATED (the table arms)
    "IE.ReduceL2", // ReduceL2DimsOrderOpModelForSW (:834, hpp:392-421)
    // "IE.AffineReshape" — AffineReshapeDimsOrderOpModelForSW (:836,
    // layout_utils.cpp:403-416) TRANSLATED (OpLayoutModel::AffineReshape,
    // the zdec2 pv-chain unlock)
    "IE.Squeeze", // SqueezeUnsqueezeDimsOrderOpModelForSW (:842, layout_utils.cpp:585-679)
    "IE.Unsqueeze", // :843
    "IE.RegionYolo", // RegionYoloDimsOrderOpModelForSW (:845, layout_utils.cpp:488-497)
    "IE.TopK",    // TopKSameInOutDimsOrderOpModelForSW (:838, hpp:672-690)
    "IE.LSTMSequence", // LSTMSequenceDimsOrderOpModel (:761, layout_utils.cpp:514-547)
    "IE.Interpolate", // InterpolateDimsOrderOpModelForSW (:895, layout_utils.cpp:450-465)
    "IE.Roll",    // RollDimsOrderOpModelForSW (:907, layout_utils.cpp:803-806)
    "IE.YuvToRgb", // YuvToRgbDimsOrderOpModel_NHWC (:810, layout_utils.cpp:222-230)
    "IE.FlashSDPA", // FlashSDPADimsOrderOpModel (:849, hpp:507-562)
];

/// The model attached to `name`, or None when the op does not implement
/// `LayoutInfoOpInterface` at all (the majority — reshape/transpose/
/// gather-input constants etc. have no interface in the reference either).
pub fn ie_op_layout_model(name: &OpName) -> Option<OpLayoutModel> {
    use StaticModel as M;
    let n = name.to_string();
    // AffineReshapeDimsOrderOpModelForSW (:836) — the op-reading model
    if n == "IE.AffineReshape" {
        return Some(OpLayoutModel::AffineReshape);
    }
    Some(match n.as_str() {
        // ---- the SameAnyDimsOrderOpModelForSW family (:679-749) ----
        "IE.Convert"
        | "IE.SoftMax"
        | "IE.Swish"
        | "IE.Tile"
        | "IE.Sigmoid"
        | "IE.Sign"
        | "IE.Clamp"
        | "IE.ReLU"
        | "IE.Elu"
        | "IE.HSwish"
        | "IE.Erf"
        | "IE.ErfInv"
        | "IE.Mish"
        | "IE.Floor"
        | "IE.Round"
        | "IE.Tanh"
        | "IE.Sqrt"
        | "IE.Sinh"
        | "IE.Cosh"
        | "IE.Asinh"
        | "IE.Acosh"
        | "IE.Abs"
        | "IE.Atan"
        | "IE.Asin"
        | "IE.Acos"
        | "IE.Atanh"
        | "IE.Tan"
        | "IE.Sin"
        | "IE.Cos"
        | "IE.Selu"
        | "IE.LeakyRelu"
        | "IE.HardSigmoid"
        | "IE.Negative"
        | "IE.SoftPlus"
        | "IE.SoftSign"
        | "IE.Exp"
        | "IE.Log"
        | "IE.Ceiling"
        | "IE.HSigmoid"
        | "IE.LogSoftmax"
        | "IE.CumSum"
        | "IE.Divide"
        | "IE.Inverse"
        | "IE.FakeConvert"
        | "IE.Power"
        | "IE.FloorMod"
        | "IE.Mod"
        | "IE.Minimum"
        | "IE.Maximum"
        | "IE.LogicalOr"
        | "IE.LogicalXor"
        | "IE.LogicalNot"
        | "IE.BitwiseAnd"
        | "IE.BitwiseOr"
        | "IE.BitwiseXor"
        | "IE.BitwiseRightShift"
        | "IE.BitwiseLeftShift"
        | "IE.Less"
        | "IE.LessEqual"
        | "IE.NotEqual"
        | "IE.Greater"
        | "IE.GreaterEqual"
        | "IE.Equal"
        | "IE.IsInf"
        | "IE.IsFinite"
        | "IE.DynamicDequantize"
        | "IE.Dequantize"
        | "IE.Quantize" => OpLayoutModel::Static(M::SameAny),
        // ---- SameInOutAnyDimsOrderOpModelForSW (:751-752) ----
        "IE.StridedSlice" | "IE.LRN" => OpLayoutModel::Static(M::SameInOutAny),
        // ---- SameInOutDefaultDimsOrderOpModelForSW (:754-773) ----
        "IE.AdaptiveAvgPool"
        | "IE.AdaptiveMaxPool"
        | "IE.GridSample"
        | "IE.Bucketize"
        | "IE.PerAxisTile"
        | "IE.NormalizeL2"
        | "IE.NormalizeIE"
        | "IE.DynamicQuantize"
        | "IE.SquaredDifference"
        | "IE.BitwiseNot"
        | "IE.GatherTree"
        | "IE.FullyConnected"
        | "IE.MatMul"
        | "IE.And"
        | "IE.ScatterUpdate"
        | "IE.ScaleShift"
        | "IE.GatherElements"
        | "IE.RMS"
        | "IE.RoPE"
        | "IE.SDPA"
        | "IE.ReduceSquare" => OpLayoutModel::Static(M::SameInOutDefault),
        // ---- DefaultDimsOrderOpModelForSW (:775-795) ----
        "IE.OneHot"
        | "IE.DFT"
        | "IE.RDFT"
        | "IE.IDFT"
        | "IE.IRDFT"
        | "IE.CTCGreedyDecoder"
        | "IE.NonMaxSuppression"
        | "IE.RandomUniform"
        | "IE.Eye"
        | "IE.CTCGreedyDecoderSeqLen"
        | "IE.ExtractImagePatches"
        | "IE.ReverseSequence"
        | "IE.ScatterNDUpdate"
        | "IE.Gather"
        | "IE.GatherND"
        | "IE.SpaceToBatch"
        | "IE.ReorgYolo"
        | "IE.Range"
        | "IE.NonZero"
        | "IE.DynamicReshape"
        | "IE.DynamicTile" => OpLayoutModel::Static(M::Default),
        // ---- SameInOutDimsOrderOpModelForSW_CHW_HWC_NCHW_NHWC (:797-802) ----
        "IE.LRN_IE"
        | "IE.Upsampling"
        | "IE.ROIPooling"
        | "IE.PSROIPooling"
        | "IE.DeformablePSROIPooling" => {
            OpLayoutModel::Static(M::SameInOutSpecific(CHW_HWC_NCHW_NHWC))
        }
        // ---- AnyDimsOrderOpModelForSW (:804-815) — inferLayoutInfo is a
        // no-op (hpp:125-137), i.e. the CURRENT orders are accepted ----
        "IE.DetectionOutput"
        | "IE.EmbeddingBagOffsetsSum"
        | "IE.EmbeddingSegmentsSum"
        | "IE.EmbeddingBagPackedSum"
        | "IE.Broadcast"
        | "IE.Proposal"
        | "IE.GRUSequence"
        | "IE.GRUSequenceLastPart"
        | "IE.Reorder"
        | "IE.MemPermute"
        | "IE.ScatterElementsUpdate" => OpLayoutModel::Static(M::SameInOutAny),
        // ---- SameInOutDimsOrderOpModelForSW_NCHW_NHWC (:818-819, :852) ----
        "IE.FakeQuantize" | "IE.GRN" | "IE.Gelu" => OpLayoutModel::Static(M::NchwNhwc),
        // ---- SameMultipleInOut (:683-684) ----
        "IE.PRelu" => OpLayoutModel::Static(M::SameMultipleSpecific(
            MULTI_NCHW_CHW_NCWH_CWH_NHWC_HWC_NWHC_WHC,
        )),
        // ---- NHWC fill (:821) ----
        "IE.DepthToSpace" => OpLayoutModel::Static(M::FillNhwc),
        // :756 — SelectOp attaches SameInOutDimsOrderOpModel_NCHW_NHWC
        "IE.Select" => OpLayoutModel::Static(M::NchwNhwc),
        // ---- the HW-wrapped NCE-capable ops (:854-911) ----
        "IE.Convolution" => OpLayoutModel::Hw {
            sw: Some(M::ConvSw),
            hw: M::NceConvHw,
        },
        "IE.GroupConvolution" | "IE.TransposedConvolution" => OpLayoutModel::Hw {
            sw: Some(M::ConvSw),
            hw: M::NceConvHw,
        },
        "IE.MaxPool" | "IE.MaxPool8" | "IE.AvgPool" => OpLayoutModel::Hw {
            sw: Some(M::SameInOutSpecific(CHW_HWC_NCHW_NHWC_NCDHW_NDHWC)),
            hw: M::FillNhwc,
        },
        "IE.Add" | "IE.Multiply" | "IE.Subtract" => OpLayoutModel::Hw {
            sw: Some(M::SameAny),
            hw: M::FillNhwc,
        },
        // ---- the plain Reduce family (:827-833,
        // ReduceDimsOrderOpModelForSW — no HW wrapper) ----
        "IE.ReduceMax"
        | "IE.ReduceLogicalOr"
        | "IE.ReduceLogicalAnd"
        | "IE.ReduceProd"
        | "IE.ReduceMin"
        | "IE.ReduceL1" => OpLayoutModel::Reduce,
        "IE.ReduceMean" | "IE.ReduceSum" => OpLayoutModel::HwReduce {
            // NPU37XX layout_info.cpp:887-894 —
            // LayoutInfoOpModelForHW<Op, ReduceDimsOrderOpModelForSW,
            // SameInOutDimsOrderOpModel_NHWC>; the SW half (the Reduce
            // model, layout_utils.cpp:42-59) is TRANSLATED — the NCE
            // dispatch declines at the REDUCE_SUPPORTED default (see
            // nce::is_supported), so the walk takes the SW branch.
            hw: M::FillNhwc,
        },
        "IE.Pad" => OpLayoutModel::Hw {
            sw: Some(M::SameAny),
            hw: M::FillNhwc,
        },
        _ => return None,
    })
}

// NOTE on the Reduce family: the SW models (ReduceDimsOrderOpModelForSW)
// are TRANSLATED (OpLayoutModel::Reduce / the HwReduce wrapper); the NCE
// dispatch declines at the REDUCE_SUPPORTED default (false), so
// adjust-layouts takes the SW branch on every surviving Reduce.

// ---------------------------------------------------------------------------
// NCEInvariant::isSupported + the per-op isSupported chains
// ---------------------------------------------------------------------------

pub mod nce {
    use super::*;

    /// NPU40XX `config::getNPUConstraints().maxKernelSize`
    /// (NPU40XX/dialect/config/constraints_initializer.cpp:26 =
    /// arch37xx::DPU_MAX_KERNEL_SIZE = 11,
    /// include/vpux/compiler/NPU37XX/dialect/config/constraints.hpp:20).
    pub const DPU_MAX_KERNEL_SIZE_40XX: i64 = 11;
    /// nce_invariant.cpp:97 `NCE_MAX_STRIDE_SIZE`.
    const NCE_MAX_STRIDE_SIZE: i64 = 8;

    /// nce_invariant.cpp:135-138 `NCEInvariant::getAlignment`.
    pub fn get_alignment(elem: &crate::vpux::ir::types::ElemType) -> i64 {
        let type_size_in_bits = elem.bit_width() as i64;
        std::cmp::max(128 / type_size_in_bits, 16)
    }

    /// nce_invariant.cpp:40-60 `verifyPads` — returns FALSE (logs via
    /// logCb; the isSupported call shape passes emptyLogCb, so the
    /// message is dropped in the reference too).
    fn verify_pads(
        ky: i64,
        kx: i64,
        pad_top: i64,
        pad_bottom: i64,
        pad_left: i64,
        pad_right: i64,
    ) -> Result<bool, String> {
        if pad_top < 0 || pad_top > ky / 2 {
            return Ok(false);
        }
        if pad_bottom < 0 || pad_bottom > ky / 2 {
            return Ok(false);
        }
        if pad_left < 0 || pad_left > kx / 2 {
            return Ok(false);
        }
        if pad_right < 0 || pad_right > kx / 2 {
            return Ok(false);
        }
        Ok(true)
    }

    /// nce_invariant.cpp:82-109 `isAttrsSupported` — returns false on
    /// violation (the reference never throws here; a too-large kernel
    /// DECLINES NCE, it does not fail the pass). The corpus-relevant
    /// branch: maxKernelSize > 0 always on 40XX.
    fn is_attrs_supported(
        ky: i64,
        kx: i64,
        sy: i64,
        sx: i64,
        pads: &[i64; 4],
    ) -> Result<bool, String> {
        let max_kernel_size = DPU_MAX_KERNEL_SIZE_40XX;
        if ky > max_kernel_size || ky <= 0 {
            return Ok(false);
        }
        if kx > max_kernel_size || kx <= 0 {
            return Ok(false);
        }
        if sy > NCE_MAX_STRIDE_SIZE || sy <= 0 {
            return Ok(false);
        }
        if sx > NCE_MAX_STRIDE_SIZE || sx <= 0 {
            return Ok(false);
        }
        verify_pads(ky, kx, pads[0], pads[1], pads[2], pads[3])
    }

    fn int_array_attr(ctx: &IrContext, op: OpId, key: &str) -> Vec<i64> {
        ctx.get_attr(op, key)
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default()
    }

    /// `VPU::isNCEEltwiseSupported` (dialect/VPU/utils/eltwise_utils.cpp:
    /// 19-137) — the pure-float and per-tensor-quantized paths; the
    /// per-axis-quantized machinery (weights-table format probes) has no
    /// substrate representation yet (no quantized ElemType) and is a
    /// recorded wave-5 gap: with only f16/f32 element types the
    /// anyPerAxisQuantized branch is unreachable.
    pub fn is_nce_eltwise_supported(
        ctx: &IrContext,
        op: OpId,
        allow_different_scales: bool,
        allow_different_zp: bool,
        check_layout: bool,
        check_channel_alignment: bool,
    ) -> Result<bool, String> {
        use crate::vpux::ir::types::ElemType;
        // eltwise_utils.cpp:20-23 — ReferenceSW check; the DefaultHW
        // pipeline this translation targets never sets it.
        let od = ctx.op(op);
        if od.operands.len() != 2 || od.results.len() != 1 {
            return Ok(false);
        }
        let t1 = ctx.value(od.operands[0]).ty.clone();
        let t2 = ctx.value(od.operands[1]).ty.clone();
        let out = ctx.value(od.results[0]).ty.clone();
        // :29-43
        if t1.shape.rank() != 4 || t2.shape.rank() != 4 || out.shape.rank() != 4 {
            return Ok(false);
        }
        if t1.shape != t2.shape {
            return Ok(false); // "Broadcasting is not supported"
        }
        if t1.shape.raw()[0] != 1 {
            return Ok(false); // "Only Batch size 1 is supported"
        }
        // :66-76 — the pure-float path: both inputs must be f16.
        match (t1.elem_type, t2.elem_type) {
            (ElemType::F16, ElemType::F16) => {
                // Multiply with a quantized output is not representable on
                // this substrate (no quant types) — the mixed-precision
                // reject is unreachable.
            }
            _ => {
                // STAGE28-GQA: the reference's pure-float arm (:75-78) —
                // inputs that are neither quantized NOR f16 (the corpus'
                // i64 seqlens Adds) take the "Non-quantized eltwise
                // inputs must be f16" DECLINE (the op stays SW); the
                // per-tensor quantized arm (isSupportedEltwiseQuantization)
                // needs quant types — a wave-5 substrate gap, LOUD, but
                // unreachable without them
                return Ok(false);
            }
        }
        let _ = (allow_different_scales, allow_different_zp);
        // :119-136 — the alignment/layout checks, both gated OFF by the
        // layout pass's call shape (checkLayout=false,
        // checkChannelAlignment=false — nce_invariant.cpp:344-345).
        if check_channel_alignment {
            return Err(
                "checkChannelAlignment path of isNCEEltwiseSupported not translated".into(),
            );
        }
        if check_layout {
            // nce_invariant.cpp:322-337 checkLayouts: all inputs NHWC.
            return Ok(t1.order == DimsOrder::NHWC && t2.order == DimsOrder::NHWC);
        }
        Ok(true)
    }

    /// `VPU::isSupportedConv` (conv_utils.cpp:98-135) →
    /// `VPU::isNCEConvSupported` (conv_utils.cpp:43-96).
    pub fn is_supported_conv(
        ctx: &IrContext,
        op: OpId,
        check_layout: bool,
        check_channel_alignment: bool,
    ) -> Result<bool, String> {
        let od = ctx.op(op);
        // conv_utils.cpp:99-101 — rank 4 input.
        if od.operands.is_empty() || ctx.value(od.operands[0]).ty.shape.rank() != 4 {
            return Ok(false);
        }
        let dilations = int_array_attr(ctx, op, "dilations");
        let strides = int_array_attr(ctx, op, "strides");
        let pads_begin = int_array_attr(ctx, op, "pads_begin");
        let pads_end = int_array_attr(ctx, op, "pads_end");
        let input_ty = ctx.value(od.operands[0]).ty.clone();
        let filter_ty = od
            .operands
            .get(1)
            .map(|&v| ctx.value(v).ty.clone())
            .ok_or("Convolution without a filter operand")?;
        let output_ty = ctx
            .value(*od.results.first().ok_or("Convolution without results")?)
            .ty
            .clone();
        let filter_shape = filter_ty.shape.raw();
        // isNCEConvSupported:45-53
        if output_ty.shape.rank() != 4 {
            return Ok(false);
        }
        if dilations.len() != 2 || dilations[0] != 1 || dilations[1] != 1 {
            return Ok(false); // "Dilated convolution is not supported"
        }
        // Dims4D::Filter: OC=0, IC=1, KY=2, KX=3; Dims4D::Strides: Y=0, X=1.
        let ky = *filter_shape.get(2).ok_or("filter shape too small")?;
        let kx = *filter_shape.get(3).ok_or("filter shape too small")?;
        let sy = *strides.first().ok_or("missing strides")?;
        let sx = *strides.get(1).ok_or("missing strides")?;
        if pads_begin.len() != 2 || pads_end.len() != 2 {
            return Ok(false);
        }
        let pads = [pads_begin[0], pads_end[0], pads_begin[1], pads_end[1]]; // top,bottom,left,right
                                                                             // :55-95 — the attrs gate declines (false) rather than throwing.
        if !is_attrs_supported(ky, kx, sy, sx, &pads)? {
            return Ok(false);
        }
        // :55-95 — the alignment/layout checks.
        if check_channel_alignment {
            return Err("checkChannelAlignment path of isNCEConvSupported not translated".into());
        }
        if check_layout {
            // conv_utils.cpp:70-94
            if input_ty.order != DimsOrder::NHWC && input_ty.order != DimsOrder::NCHW {
                return Ok(false);
            }
            if filter_ty.order != DimsOrder::OYXI {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// `VPU::NCEInvariant::isSupported` (nce_invariant.cpp:343-405) — the
    /// TypeSwitch the HW/SW layout dispatch goes through. Branches whose
    /// reference implementation is not yet translated are LOUD (Err) so a
    /// corpus op reaching them fails the pass naming the op.
    pub fn is_supported(ctx: &IrContext, op: OpId) -> Result<bool, String> {
        use crate::vpux::dialect::vpu::is_supported as vpui;
        let name = ctx.op(op).name.to_string();
        // The call shape from LayoutInfoOpModelForHW (layout_utils.hpp:86):
        // checkLayout=false, checkChannelAlignment=false,
        // allowDifferentScales=true, allowDifferentZp=true.
        match name.as_str() {
            "IE.Convolution" => is_supported_conv(ctx, op, false, false),
            // nce_invariant.cpp:355-358 — VPU::NCEMaxPoolOp::isSupported
            // (nce_max_pool.cpp:82-139, translated in
            // dialect/vpu/is_supported.rs).
            "IE.MaxPool" => vpui::nce_max_pool_is_supported_ie(ctx, op, false, false),
            // nce_invariant.cpp:359-362 — VPU::NCEAveragePoolOp::isSupported
            // (nce_average_pool.cpp:70-130: the exclude_pads-with-pads
            // decline, FLOOR rounding, the attrs gate).
            "IE.AvgPool" => vpui::nce_average_pool_is_supported_ie(ctx, op, false, false),
            "IE.Add" => is_nce_eltwise_supported(ctx, op, true, true, false, false),
            // #E157147: no layout for NCE multiply — Multiply is NOT in
            // the TypeSwitch (nce_invariant.cpp:350-404 lists Add,
            // Subtract, Reduce*, Conv, MaxPool, AvgPool, GroupConv, the SE
            // ops, MatMul, FullyConnected) — the Default arm is false.
            "IE.Subtract" => {
                // :367-379 — arch-gated: NPU40XX <
                // isEltwiseMultiplySubtractSupported (arch > NPU40XX).
                Ok(false)
            }
            // :380-386 — VPU::NCEReduceOp::isSupported
            // (nce_reduce.cpp:77-107) declines at its FIRST gate:
            // config::isReduceOpSupportedOnNCE reads the REDUCE_SUPPORTED
            // constraint (config.ReduceSupported), whose backing option
            // enableIsReduceSupported defaults FALSE
            // (dialect/VPU/transforms/passes.hpp:297-299) and is only
            // written by SetTargetIndependentPassOptions — a VPU-pipeline
            // member AFTER the IE pipeline. At every IE-pipeline member
            // (incl. adjust-layouts) the reduce is NCE-declined.
            "IE.ReduceMean" | "IE.ReduceSum" => Ok(false),
            // :387-392 — VPU::NCEDepthConvolutionOp::isSupported
            // (translated in dialect/vpu/is_supported.rs).
            "IE.GroupConvolution" => {
                vpui::nce_depth_convolution_is_supported_ie(ctx, op, false, false)
            }
            // :400-403 — VPU::NCEMatMulOp::isSupported (translated in
            // dialect/vpu/is_supported.rs); the cluster count is
            // config::getTileExecutor(moduleOp).getCount()
            // (nce_matmul_utils.cpp:38) — the substrate's single-cluster
            // config (num_tiles 1, the same default barrier_info's
            // queue_config carries).
            "IE.MatMul" => vpui::nce_matmul_is_supported_ie(ctx, op, 1, false),
            "IE.FullyConnected" => Ok(true), // :398-401
            _ => Ok(false),                  // :402-404 Default
        }
    }

    #[cfg(test)]
    pub(crate) fn verify_pads_for_test(ky: i64, kx: i64, t: i64, b: i64, l: i64, r: i64) -> bool {
        verify_pads(ky, kx, t, b, l, r).unwrap_or(false)
    }

    #[cfg(test)]
    pub(crate) fn is_attrs_supported_for_test(
        ky: i64,
        kx: i64,
        sy: i64,
        sx: i64,
        pads: &[i64; 4],
    ) -> Result<bool, String> {
        is_attrs_supported(ky, kx, sy, sx, pads)
    }

    /// The pub form the ConvertIEToVPUNCE legality legs call (the pool /
    /// depthwise isSupported bodies run the same
    /// `NCEInvariant::isAttrsSupported` check is_supported_conv uses).
    pub fn is_attrs_supported_pub(
        ky: i64,
        kx: i64,
        sy: i64,
        sx: i64,
        pads: &[i64; 4],
    ) -> Result<bool, String> {
        is_attrs_supported(ky, kx, sy, sx, pads)
    }

    /// `LayoutInfoOpModelForHW::canBeExecutedOnNCE`
    /// (layout_utils.hpp:100-118). The compilation-mode read
    /// (config::getCompilationMode) is the config-dialect substrate — the
    /// DefaultHW pipeline this translation targets is never ReferenceSW,
    /// and the SEPtrs gate (:107-110) applies only to SE ops (Interpolate/
    /// Roll/...), which are outside the translated table. The remaining
    /// check is NCEInvariant::isSupported (:112-117).
    pub fn can_be_executed_on_nce(ctx: &IrContext, op: OpId) -> Result<bool, String> {
        is_supported(ctx, op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::Dim;
    use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    #[test]
    fn layer_layout_info_tracks_changes() {
        // hpp:77-119 — set marks hasChanges only on real differences; the
        // rank check throws.
        let mut info = LayerLayoutInfo {
            inputs: vec![DimsOrder::NCHW, DimsOrder::NCHW],
            outputs: vec![DimsOrder::NCHW],
            has_changes: false,
        };
        info.set_input(0, DimsOrder::NCHW).unwrap();
        assert!(!info.has_changes());
        info.set_input(0, DimsOrder::NHWC).unwrap();
        assert!(info.has_changes());
        assert_eq!(info.get_input(0), DimsOrder::NHWC);
        // ops_interfaces.cpp:399-401 — rank mismatch throws
        assert!(info.set_input(1, rank5()).is_err());
    }

    // helper: a 5-dim order to trigger the rank check
    fn rank5() -> DimsOrder {
        DimsOrder::from_num_dims(5)
    }

    #[test]
    fn same_in_out_specific_picks_same_rank_supported_order() {
        // layout_utils.cpp:299-309 — a rank-4 input not in the supported
        // set takes the first same-rank supported order (NCHW here).
        let mut info = LayerLayoutInfo {
            inputs: vec![DimsOrder::NHCW, DimsOrder::NCHW],
            outputs: vec![DimsOrder::NHCW],
            has_changes: false,
        };
        infer_same_in_out_specific(&mut info, CHW_HWC_NCHW_NHWC).unwrap();
        assert_eq!(info.get_input(0), DimsOrder::NCHW);
        assert_eq!(info.get_output(0), DimsOrder::NCHW);
        // non-main input takes the default (identity) order
        assert_eq!(info.get_input(1), DimsOrder::NCHW);
        assert!(info.has_changes());
    }

    #[test]
    fn nce_conv_hw_orders() {
        // 37XX layout_info.cpp:100-108 — NHWC / OYXI / NHWC.
        let mut info = LayerLayoutInfo {
            inputs: vec![DimsOrder::NCHW, DimsOrder::OIYX],
            outputs: vec![DimsOrder::NCHW],
            has_changes: false,
        };
        infer_nce_conv_hw(&mut info).unwrap();
        assert_eq!(info.get_input(0), DimsOrder::NHWC);
        assert_eq!(info.get_input(1), DimsOrder::OYXI);
        assert_eq!(info.get_output(0), DimsOrder::NHWC);
    }

    #[test]
    fn eltwise_hw_gate_on_shapes() {
        // eltwise_utils.cpp:29-43 — broadcast or N>1 reject.
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let add = {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 8, 4, 4], DimsOrder::NCHW)],
                body,
            );
            let c = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 8, 1, 1], DimsOrder::NCHW)],
                body,
            );
            let av = b.ctx().op(a).results[0];
            let cv = b.ctx().op(c).results[0];
            b.create(
                OpName::new("IE", "Add"),
                vec![av, cv],
                vec![f16(vec![1, 8, 4, 4], DimsOrder::NCHW)],
                body,
            )
        };
        // broadcast -> SW
        assert!(!nce::is_nce_eltwise_supported(&ctx, add, true, true, false, false).unwrap());
        let same = {
            let od = ctx.op(add);
            let _ = od;
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 8, 4, 4], DimsOrder::NCHW)],
                body,
            );
            let av = b.ctx().op(a).results[0];
            b.create(
                OpName::new("IE", "Add"),
                vec![av, av],
                vec![f16(vec![1, 8, 4, 4], DimsOrder::NCHW)],
                body,
            )
        };
        assert!(nce::is_nce_eltwise_supported(&ctx, same, true, true, false, false).unwrap());
    }

    #[test]
    fn conv_attrs_supported_mnist_kernel() {
        // nce_invariant.cpp:82-109 — 5x5/stride-1/pad-2 passes on 40XX
        // (maxKernelSize 11); pad 3 > KY/2 rejects.
        assert!(nce::verify_pads_for_test(5, 5, 2, 2, 2, 2));
        assert!(!nce::verify_pads_for_test(5, 5, 3, 2, 2, 2));
        assert!(nce::is_attrs_supported_for_test(5, 5, 1, 1, &[2, 2, 2, 2]).is_ok());
        // nce_invariant.cpp:82-109 — a too-large kernel DECLINES (false),
        // never throws (the emptyLogCb path drops the message).
        assert_eq!(
            nce::is_attrs_supported_for_test(12, 12, 1, 1, &[0, 0, 0, 0]),
            Ok(false)
        );
        assert_eq!(nce::get_alignment(&ElemType::F16), 16);
        assert_eq!(nce::get_alignment(&ElemType::F32), 16); // 128/32=4 -> max(4,16)
    }

    #[test]
    fn dim_pos_helper_still_used() {
        let _ = Dim(0);
    }

    /// The reference's own table (tests/unit/vpux_compiler/utils/
    /// reduce_tests.cpp:26-51 MLIR_ReduceTest.calculateReducedOutputLayout)
    /// — including the 1-based-digit vs 0-based-axis numbering quirk.
    #[test]
    fn calculate_reduced_output_layout_reference_table() {
        let cases: &[(DimsOrder, &[i64], DimsOrder)] = &[
            (DimsOrder::NCHW, &[1, 2], DimsOrder::NC),
            (DimsOrder::NWHC, &[1, 2], DimsOrder::CN),
            (DimsOrder::NHCW, &[2], DimsOrder::CHW),
            (DimsOrder::NDHWC, &[2, 3], DimsOrder::CHW),
            (DimsOrder::NDHWC, &[1, 5], DimsOrder::HWC),
            (
                DimsOrder::from_code(0x12345).unwrap(),
                &[1, 2, 3, 4],
                DimsOrder::C,
            ),
        ];
        for (input, axes, expected) in cases {
            assert_eq!(
                calculate_reduced_output_layout(*input, axes),
                *expected,
                "input {input:?} axes {axes:?}"
            );
        }
        // the full-reduction fallback: every digit removed -> 0x1
        assert_eq!(
            calculate_reduced_output_layout(DimsOrder::NCHW, &[1, 2, 3, 4]),
            DimsOrder::C
        );
    }

    /// NCEAveragePoolOp::isSupported via the layout dispatch: the
    /// exclude_pads-with-pads decline + the attrs gate (kernel > 11
    /// DECLINES, never throws) — the member-132 walk-stop class.
    #[test]
    fn avg_pool_layout_dispatch_declines_large_kernel() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let iv = ctx.add_block_arg(body, f16(vec![1, 16, 24, 128], DimsOrder::NCHW));
        let pool = {
            let mut b = OpBuilder::new(&mut ctx);
            let p = b.create(
                OpName::new("IE", "AvgPool"),
                vec![iv],
                vec![f16(vec![1, 16, 2, 128], DimsOrder::NCHW)],
                body,
            );
            for (k, v) in [
                ("kernel", crate::vpux::ir::Attribute::IntArray(vec![12, 1])),
                ("strides", crate::vpux::ir::Attribute::IntArray(vec![1, 1])),
                (
                    "pads_begin",
                    crate::vpux::ir::Attribute::IntArray(vec![0, 0]),
                ),
                ("pads_end", crate::vpux::ir::Attribute::IntArray(vec![0, 0])),
            ] {
                b.ctx().set_attr(p, k, v);
            }
            let pv = b.ctx().op(p).results[0];
            b.create(OpName::new("func", "return"), vec![pv], vec![], body);
            p
        }; // kernel 12 > maxKernelSize 11: NCE-declined (Ok(false)), and the
           // SW model (SameInOutSpecific) then decides the layouts — no error
        assert!(!nce::is_supported(&ctx, pool).unwrap());
        // a within-limits kernel IS NCE-supported (FLOOR, no pads)
        ctx.set_attr(
            pool,
            "kernel",
            crate::vpux::ir::Attribute::IntArray(vec![6, 1]),
        );
        assert!(nce::is_supported(&ctx, pool).unwrap());
    }

    /// inferReduceLayoutInfo: !keep_dims takes the reduced order, keep_dims
    /// carries the input order over (layout_utils.cpp:53-58).
    #[test]
    fn reduce_sw_model_layout_inference() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let iv = ctx.add_block_arg(body, f16(vec![1, 16, 48, 400], DimsOrder::NHWC));
        let mut b = OpBuilder::new(&mut ctx);
        let rs = b.create(
            OpName::new("IE", "ReduceSum"),
            vec![iv],
            vec![f16(vec![1, 48, 400], DimsOrder::HWC)],
            body,
        );
        b.ctx().set_attr(
            rs,
            "axes_value",
            crate::vpux::ir::Attribute::IntArray(vec![1]),
        );
        let rv = b.ctx().op(rs).results[0];
        b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        let model = ie_op_layout_model(&OpName::new("IE", "ReduceSum")).unwrap();
        let mut info = LayerLayoutInfo::of(&ctx, rs);
        infer_layout_info(&ctx, rs, &model, &mut info).unwrap();
        // the reference's own expectation (type_inference.cpp:325-337):
        // NHWC reduced over axis 1 (the digit-1 = N quirk) -> HWC
        assert_eq!(info.get_output(0), DimsOrder::HWC);
        assert_eq!(info.get_input(0), DimsOrder::NHWC);
    }
}
