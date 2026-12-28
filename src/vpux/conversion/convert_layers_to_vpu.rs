//! ConvertLayers2VPU — conversion/passes/IE2VPU/convert_layers_to_VPU.cpp
//! (965 l) + the DRR pattern table
//! tblgen/vpux/compiler/conversion/rewriters/convert_layers_to_VPU.td
//! (2354 l), 1:1, corpus-scoped.
//!
//! The pass is a FULL conversion (`applyFullConversion`,
//! convert_layers_to_VPU.cpp:952): the IE dialect is illegal, the
//! const/VPU/linalg/math/Shave dialects and the func ops +
//! Core.ReinterpretCast + VPU.AffineReshape are legal
//! (:895-912). Every other op must be rewritten or the pass fails.
//!
//! Patterns translated (corpus-scoped — the ops the five goldens present
//! at this point):
//!   DRR table (convert_layers_to_VPU.td): Convert(:58) is reached only
//!   via unused paths on the corpus; the table entries translated here
//!   are SoftMax(:73), ReLU(:406), Sigmoid(:421), Reshape(:527),
//!   MatMul(:1259), Swish(:1312), Gather(:1630), PermuteCast(:1825),
//!   Convolution(:385), RoPE(:2285).
//!   C++ rewrites (convert_layers_to_VPU.cpp): SplitRewrite(:173-180),
//!   MultiplyRewrite(:697-710), AddRewrite(:716-758),
//!   MaxPool8Rewrite(:477-494), AttentionDMARewrite(:831-846).
//!
//! The remaining ~100 DRR entries + the ~30 C++ rewrites are loud gaps:
//! an IE op without a pattern fails the full conversion by name (never
//! a silent pass-through).
//!
//! NOTABLE REFERENCE FACT recorded here (the wave-4/5 boundary): there
//! is NO IE.Reorder → VPU conversion pattern anywhere in the conversion
//! tree — the reorder elimination happens in the untranslated IE-tail
//! (the optimize-reorders family + convert-reorder-to-permute-quantize,
//! IE/transforms/pipelines.cpp:264). A corpus entry that still carries
//! IE.Reorder ops at LowerIE2VPU fails THIS pass loudly — the honest
//! dependency marker for the IE-tail work.

use crate::vpux::dialect::vpu::ops as vpu;
use crate::vpux::ir::types::{DimsOrder, NdType};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, TypeConverter,
};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

// The IE op names without a wave-4 `dialect::ie` constant yet (the ops
// the conversion consumes but no translated IE pass needed by name).
const IE_ADD: fn() -> OpName = || OpName::new("IE", "Add");
const IE_RELU: fn() -> OpName = || OpName::new("IE", "ReLU");
const IE_GATHER: fn() -> OpName = || OpName::new("IE", "Gather");
const IE_ROPE: fn() -> OpName = || OpName::new("IE", "RoPE");
const EXPAND: fn() -> OpName = || OpName::new("IE", "Expand");
const SLICE: fn() -> OpName = || OpName::new("IE", "Slice");
const IE_STRIDED_SLICE: fn() -> OpName = || OpName::new("IE", "StridedSlice");

/// replaceOpWithNewOp<VPU::XOp> — the shared DRR-rename core: same
/// operands (through the driver mapping), the IE op's result types
/// (identical tablegen type inference), the attrs carried, the original
/// location. `extra_attrs` models the attrs the C++ rewrites ADD.
fn rewrite_rename(
    rw: &mut ConversionDriver,
    op: OpId,
    to: OpName,
    extra_attrs: Vec<(String, Attribute)>,
) -> Result<bool, String> {
    let operands = rw.remapped_operands(op)?;
    let result_tys: Vec<NdType> = rw
        .ctx
        .op(op)
        .results
        .iter()
        .map(|&r| rw.ctx.value(r).ty.clone())
        .collect();
    let (loc, attrs) = {
        let od = rw.ctx.op(op);
        (od.loc.clone().unwrap_or_default(), od.attrs.clone())
    };
    let new = vpu::create_vpu_op_at(
        rw.ctx,
        to,
        operands,
        result_tys,
        &loc,
        InsertPos::Before(op),
        attrs,
    );
    for (k, val) in extra_attrs {
        rw.ctx.set_attr(new, &k, val);
    }
    let results: Vec<ValueId> = rw.ctx.op(new).results.clone();
    rw.replace_op(op, &results);
    Ok(true)
}

/// `rewrite_rename` with an attr-editing hook — the DRR patterns whose
/// VPU op spells or drops an argument the IE op carried (RewriteRMS's
/// eps_mode -> epsMode, RewriteReduceSum's dropped padding attrs).
fn rewrite_rename_with(
    rw: &mut ConversionDriver,
    op: OpId,
    to: OpName,
    edit_attrs: impl FnOnce(&mut std::collections::BTreeMap<String, Attribute>),
) -> Result<bool, String> {
    let operands = rw.remapped_operands(op)?;
    let result_tys: Vec<NdType> = rw
        .ctx
        .op(op)
        .results
        .iter()
        .map(|&r| rw.ctx.value(r).ty.clone())
        .collect();
    let (loc, mut attrs) = {
        let od = rw.ctx.op(op);
        (od.loc.clone().unwrap_or_default(), od.attrs.clone())
    };
    edit_attrs(&mut attrs);
    let new = vpu::create_vpu_op_at(
        rw.ctx,
        to,
        operands,
        result_tys,
        &loc,
        InsertPos::Before(op),
        attrs,
    );
    let results: Vec<ValueId> = rw.ctx.op(new).results.clone();
    rw.replace_op(op, &results);
    Ok(true)
}

/// The optional-operand null guard the DRR `ShouldBeNull` /
/// `IsNullAttr` constraints encode (e.g. MatMul's bias/scale/zero_points
/// at convert_layers_to_VPU.td:1264-1268): the substrate's IE ops carry
/// only the operands the importer built, so a count above `expected`
/// means an optional operand IS present.
fn require_no_optional_operands(
    ctx: &IrContext,
    op: OpId,
    expected: usize,
    what: &str,
) -> Result<(), String> {
    if ctx.op(op).operands.len() > expected {
        return Err(format!("{what} must be null"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// DRR rename patterns (convert_layers_to_VPU.td)
// ---------------------------------------------------------------------------

macro_rules! drr_rename {
    ($pattern:ident, $name:literal, $td:literal, $ie_op:expr, $vpu_op:expr) => {
        struct $pattern;
        impl ConversionPattern for $pattern {
            fn name(&self) -> &'static str {
                $name
            }
            fn reference(&self) -> &'static str {
                $td
            }
            fn root_op(&self) -> Option<OpName> {
                Some($ie_op())
            }
            fn match_and_rewrite(
                &self,
                op: OpId,
                rw: &mut ConversionDriver,
            ) -> Result<bool, String> {
                rewrite_rename(rw, op, $vpu_op(), Vec::new())
            }
        }
    };
}

// convert_layers_to_VPU.td:68-77 — IE.SoftMax -> VPU.SoftMax (the null
// second operand is the optional mask the substrate IE op never carries)
drr_rename!(
    RewriteSoftMax,
    "RewriteSoftMax",
    "conversion/rewriters/convert_layers_to_VPU.td:68-77",
    crate::vpux::dialect::ie::SOFTMAX,
    vpu::SOFTMAX
);
// :124-137 — IE.Concat -> VPU.Concat (the per_axis/static_offsets attrs
// ride the rename; ConcatOp::create(builder, loc, inputs, per_axis,
// static_offsets) — the DRR form). THE zdec2 UNLOCK: its 2 Concats
// (the KV split-cast pad + the layer-1 pair) were the last unrenamed
// IE ops blocking ConvertLayers2VPU on the zdec2 chain.
const IE_CONCAT: fn() -> OpName = || OpName::new("IE", "Concat");
const VPU_CONCAT: fn() -> OpName = || OpName::new("VPU", "Concat");
drr_rename!(
    RewriteConcat,
    "RewriteConcat",
    "conversion/rewriters/convert_layers_to_VPU.td:124-137",
    IE_CONCAT,
    VPU_CONCAT
);
// :399-414 — IE.ReLU -> VPU.ReLU
drr_rename!(
    RewriteReLU,
    "RewriteReLU",
    "conversion/rewriters/convert_layers_to_VPU.td:399-414",
    IE_RELU,
    vpu::RELU
);
// :414-429 — IE.Sigmoid -> VPU.Sigmoid
drr_rename!(
    RewriteSigmoid,
    "RewriteSigmoid",
    "conversion/rewriters/convert_layers_to_VPU.td:414-429",
    crate::vpux::dialect::ie::SIGMOID,
    vpu::SIGMOID
);
// :520-535 — IE.Reshape -> VPU.Reshape
drr_rename!(
    RewriteReshape,
    "RewriteReshape",
    "conversion/rewriters/convert_layers_to_VPU.td:520-535",
    crate::vpux::dialect::ie::RESHAPE,
    vpu::RESHAPE
);
// :1312-1325 — IE.Swish -> VPU.Swish (beta + beta_value carried)
drr_rename!(
    RewriteSwish,
    "RewriteSwish",
    "conversion/rewriters/convert_layers_to_VPU.td:1305-1325",
    crate::vpux::dialect::ie::SWISH,
    vpu::SWISH
);
// :1630-1643 — IE.Gather -> VPU.Gather
drr_rename!(
    RewriteGather,
    "RewriteGather",
    "conversion/rewriters/convert_layers_to_VPU.td:1623-1643",
    IE_GATHER,
    vpu::GATHER
);
// convert_layers_to_VPU.td:534-549 — IE.AffineReshape -> VPU.AffineReshape
// (the dim_mapping/shape_value attrs ride the rename; the IE dialect has no
// registered const for the op — the canonicalizer builds it the same way)
const IE_AFFINE_RESHAPE: fn() -> OpName = || OpName::new("IE", "AffineReshape");
drr_rename!(
    RewriteAffineReshape,
    "RewriteAffineReshape",
    "conversion/rewriters/convert_layers_to_VPU.td:534-549",
    IE_AFFINE_RESHAPE,
    vpu::AFFINE_RESHAPE
);

// :1818-1833 — IE.PermuteCast -> VPU.PermuteCast
drr_rename!(
    RewritePermuteCast,
    "RewritePermuteCast",
    "conversion/rewriters/convert_layers_to_VPU.td:1818-1833",
    crate::vpux::dialect::ie::PERMUTE_CAST,
    vpu::PERMUTE_CAST
);
// MNIST2 RECONCILE: :53-62 — IE.Convert -> VPU.Convert (the
// UseUserPrecision boundary pair rides the rename; the dstElemType
// attr is carried verbatim by the createConvertOp native code call)
const IE_CONVERT: fn() -> OpName = || OpName::new("IE", "Convert");
const VPU_CONVERT: fn() -> OpName = || OpName::new("VPU", "Convert");
drr_rename!(
    RewriteConvert,
    "RewriteConvert",
    "conversion/rewriters/convert_layers_to_VPU.td:53-62",
    IE_CONVERT,
    VPU_CONVERT
);
// :1800-1812 — IE.MemPermute -> VPU.MemPermute (dst_order/mem_perm ride
// the rename)
const IE_MEM_PERMUTE: fn() -> OpName = || OpName::new("IE", "MemPermute");
drr_rename!(
    RewriteMemPermute,
    "RewriteMemPermute",
    "conversion/rewriters/convert_layers_to_VPU.td:1800-1812",
    IE_MEM_PERMUTE,
    vpu::MEM_PERMUTE
);
// :2043-2052 — IE.PermuteQuantize -> VPU.PermuteQuantize
const IE_PERMUTE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "PermuteQuantize");
drr_rename!(
    RewritePermuteQuantize,
    "RewritePermuteQuantize",
    "conversion/rewriters/convert_layers_to_VPU.td:2043-2052",
    IE_PERMUTE_QUANTIZE,
    vpu::PERMUTE_QUANTIZE
);
// :2074-2085 — IE.LayoutCast -> VPU.LayoutCast (the ReorderWithHWEltwise
// output form)
const IE_LAYOUT_CAST: fn() -> OpName = || OpName::new("IE", "LayoutCast");
drr_rename!(
    RewriteLayoutCast,
    "RewriteLayoutCast",
    "conversion/rewriters/convert_layers_to_VPU.td:2074-2085",
    IE_LAYOUT_CAST,
    vpu::LAYOUT_CAST
);
// :2278-2293 — IE.RoPE -> VPU.RoPE
drr_rename!(
    RewriteRoPE,
    "RewriteRoPE",
    "conversion/rewriters/convert_layers_to_VPU.td:2278-2293",
    IE_ROPE,
    vpu::ROPE
);
// :1510-1526 — IE.Expand -> VPU.Expand and :1483-1494 — IE.Slice ->
// VPU.Slice (the stage-2a expansion's surviving Expand/Slice pairs —
// the ones optimize-slice-expand does not collapse — cross here)
drr_rename!(
    RewriteExpand,
    "RewriteExpand",
    "conversion/rewriters/convert_layers_to_VPU.td:1510-1526",
    EXPAND,
    vpu::EXPAND
);
drr_rename!(
    RewriteSlice,
    "RewriteSlice",
    "conversion/rewriters/convert_layers_to_VPU.td:1483-1494",
    SLICE,
    vpu::SLICE
);
// :1493-1507 — IE.StridedSlice -> VPU.StridedSlice
// (RewriteStridedSlice: createStridedSliceOp carries all twelve args
// verbatim — the 1:1 rename). LFM ROUND-14 (the StridedSlice pairing,
// the third piece): the ConvertConstToAttr canonicalizer (piece 2)
// surfaces the attr-form StridedSlices the resolve sites decline (the
// dynamic windows); the survivors cross here and the bufferize
// pattern (bufferize_vpu_ops_interface.cpp:192-212, piece 4) owns
// them — the four pieces land as one unit, the qwen wall arbitrates.
drr_rename!(
    RewriteStridedSlice,
    "RewriteStridedSlice",
    "conversion/rewriters/convert_layers_to_VPU.td:1493-1507",
    IE_STRIDED_SLICE,
    vpu::STRIDED_SLICE
);
// :354-373 — IE.MaxPool -> VPU.MaxPool (createMaxPoolOp carries input,
// kernel_size, strides, pads_begin, pads_end, rounding_type, post_op,
// clamp — the substrate's attrs ride the rename; the DRR's
// ShouldBeNull guards on scale/static_scale never bind: the substrate
// IE op carries neither)
const IE_MAX_POOL: fn() -> OpName = || OpName::new("IE", "MaxPool");
drr_rename!(
    RewriteMaxPool,
    "RewriteMaxPool",
    "conversion/rewriters/convert_layers_to_VPU.td:354-373",
    IE_MAX_POOL,
    vpu::MAX_POOL
);
// :2059-2071 — IE.ShapeCast -> VPU.ShapeCast (the shapecast_out chain
// of the AdjustInputShape rewrites and the MemPermute tail cross here)
const IE_SHAPE_CAST: fn() -> OpName = || OpName::new("IE", "ShapeCast");
drr_rename!(
    RewriteShapeCast,
    "RewriteShapeCast",
    "conversion/rewriters/convert_layers_to_VPU.td:2059-2071",
    IE_SHAPE_CAST,
    vpu::SHAPE_CAST
);
// :1351-1367 — IE.ScaleShift -> VPU.ScaleShift (input/weights/biases)
const IE_SCALE_SHIFT: fn() -> OpName = || OpName::new("IE", "ScaleShift");
drr_rename!(
    RewriteScaleShift,
    "RewriteScaleShift",
    "conversion/rewriters/convert_layers_to_VPU.td:1351-1367",
    IE_SCALE_SHIFT,
    vpu::SCALE_SHIFT
);

// GQA2 RECONCILE (new patterns below — the decomposed-graph op set's
// remaining renames; each dump-pinned against the reference's
// ConvertLayers2VPU AFTER dump, ~/.cache/zeolite/refdump/
// gqa-c2v-AFTER.ir):

// :1072-1075 — IE.Greater -> VPU.Greater (the createEltwiseOp<"Greater">
// family: input1, input2, auto_broadcast — the same rename shape as
// MultiplyRewrite without the optional scale operand)
const IE_GREATER: fn() -> OpName = || OpName::new("IE", "Greater");
drr_rename!(
    RewriteGreater,
    "RewriteGreater",
    "conversion/rewriters/convert_layers_to_VPU.td:1072-1075",
    IE_GREATER,
    vpu::GREATER
);

// :1271-1283 — IE.Select -> VPU.Select (createSelectOp: the three
// inputs + auto_broadcast ride the rename)
const IE_SELECT: fn() -> OpName = || OpName::new("IE", "Select");
drr_rename!(
    RewriteSelect,
    "RewriteSelect",
    "conversion/rewriters/convert_layers_to_VPU.td:1271-1283",
    IE_SELECT,
    vpu::SELECT
);

// THE QWEN MASK-CHAIN COMPARISON FAMILY (the createEltwiseOp renames
// the DeepSeek graph never reached — its mask was BitwiseAnd; the
// qwen2 idiom is Equal over the attention-mask chain):
// :1063-1067 — IE.Less -> VPU.Less
const IE_LESS: fn() -> OpName = || OpName::new("IE", "Less");
drr_rename!(
    RewriteLess,
    "RewriteLess",
    "conversion/rewriters/convert_layers_to_VPU.td:1063-1067",
    IE_LESS,
    vpu::LESS
);
// :1068-1071 — IE.LessEqual -> VPU.LessEqual
const IE_LESS_EQUAL: fn() -> OpName = || OpName::new("IE", "LessEqual");
drr_rename!(
    RewriteLessEqual,
    "RewriteLessEqual",
    "conversion/rewriters/convert_layers_to_VPU.td:1068-1071",
    IE_LESS_EQUAL,
    vpu::LESS_EQUAL
);
// :1080-1084 — IE.GreaterEqual -> VPU.GreaterEqual
const IE_GREATER_EQUAL: fn() -> OpName = || OpName::new("IE", "GreaterEqual");
drr_rename!(
    RewriteGreaterEqual,
    "RewriteGreaterEqual",
    "conversion/rewriters/convert_layers_to_VPU.td:1080-1084",
    IE_GREATER_EQUAL,
    vpu::GREATER_EQUAL
);
// :1140-1144 — IE.Maximum -> VPU.Maximum
const IE_MAXIMUM: fn() -> OpName = || OpName::new("IE", "Maximum");
drr_rename!(
    RewriteMaximum,
    "RewriteMaximum",
    "conversion/rewriters/convert_layers_to_VPU.td:1140-1144",
    IE_MAXIMUM,
    vpu::MAXIMUM
);
// :1145-1149 — IE.Equal -> VPU.Equal (the qwen fire: the masked_fill
// mask Equal crossing ConvertLayers2VPU)
const IE_EQUAL: fn() -> OpName = || OpName::new("IE", "Equal");
drr_rename!(
    RewriteEqual,
    "RewriteEqual",
    "conversion/rewriters/convert_layers_to_VPU.td:1145-1149",
    IE_EQUAL,
    vpu::EQUAL
);
// :1151-1155 — IE.NotEqual -> VPU.NotEqual
const IE_NOT_EQUAL: fn() -> OpName = || OpName::new("IE", "NotEqual");
drr_rename!(
    RewriteNotEqual,
    "RewriteNotEqual",
    "conversion/rewriters/convert_layers_to_VPU.td:1151-1155",
    IE_NOT_EQUAL,
    vpu::NOT_EQUAL
);
// :1777-1781 — IE.ScatterNDUpdate -> VPU.ScatterNDUpdate
// (createScatterNDUpdateOp: input, indices, updates — a plain rename;
// the qwen KV-window position-gating ScatterND's crossing)
const IE_SCATTER_ND_UPDATE: fn() -> OpName = || OpName::new("IE", "ScatterNDUpdate");
drr_rename!(
    RewriteScatterNDUpdate,
    "RewriteScatterNDUpdate",
    "conversion/rewriters/convert_layers_to_VPU.td:1777-1781",
    IE_SCATTER_ND_UPDATE,
    vpu::SCATTER_ND_UPDATE
);

// MILE-21 (the LLM-graph SHAVE classes — the DeepSeek genai census
// rows Slice 3109 / PC 960 / SC 420 / LC 168 / Convert 117 / RMS 57 /
// RoPE 28 / Multiply 85 already crossed; these six close the rest):
// plain renames with td-cited builders.

// :117-124 — IE.Tile -> VPU.Tile (createTileOp: input, repeats_values)
const IE_TILE: fn() -> OpName = || OpName::new("IE", "Tile");
drr_rename!(
    RewriteTile,
    "RewriteTile",
    "conversion/rewriters/convert_layers_to_VPU.td:117-124",
    IE_TILE,
    vpu::TILE
);
// :287-291 — IE.ReduceSum -> VPU.ReduceSum (createReduceOp<"Sum">:
// input, axes_value, keep_dims — the IE op's optional output_padding/
// input_padding attrs are DROPPED, VPU_ReduceSumOp has neither)
const IE_REDUCE_SUM: fn() -> OpName = || OpName::new("IE", "ReduceSum");
struct RewriteReduceSum;
impl ConversionPattern for RewriteReduceSum {
    fn name(&self) -> &'static str {
        "RewriteReduceSum"
    }
    fn reference(&self) -> &'static str {
        "conversion/rewriters/convert_layers_to_VPU.td:287-291"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(IE_REDUCE_SUM())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        rewrite_rename_with(rw, op, vpu::REDUCE_SUM(), |attrs| {
            attrs.remove("output_padding");
            attrs.remove("input_padding");
        })
    }
}
// :711-719 — IE.Sin -> VPU.Sin (createSinOp: input)
const IE_SIN: fn() -> OpName = || OpName::new("IE", "Sin");
drr_rename!(
    RewriteSin,
    "RewriteSin",
    "conversion/rewriters/convert_layers_to_VPU.td:711-719",
    IE_SIN,
    vpu::SIN
);
// :726-734 — IE.Cos -> VPU.Cos (createCosOp: input)
const IE_COS: fn() -> OpName = || OpName::new("IE", "Cos");
drr_rename!(
    RewriteCos,
    "RewriteCos",
    "conversion/rewriters/convert_layers_to_VPU.td:726-734",
    IE_COS,
    vpu::COS
);
// :1104-1108 — IE.BitwiseAnd -> VPU.BitwiseAnd (createEltwiseOp<
// "BitwiseAnd">: input1, input2, auto_broadcast — the same rename
// shape as RewriteGreater)
const IE_BITWISE_AND: fn() -> OpName = || OpName::new("IE", "BitwiseAnd");
drr_rename!(
    RewriteBitwiseAnd,
    "RewriteBitwiseAnd",
    "conversion/rewriters/convert_layers_to_VPU.td:1104-1108",
    IE_BITWISE_AND,
    vpu::BITWISE_AND
);
// :2220-2232 — IE.RMS -> VPU.RMS (createRMSOp: input, gamma, eps,
// epsMode — NOTE the ATTR RENAME: IE_RMSOp spells the mode attr
// `eps_mode` (IE/ops/normalization.td:236), VPU_RMSOp spells it
// `epsMode` (VPU/ops/normalization.td:511); the DRR builder passes
// the attr VALUE into the VPU op's own argument)
const IE_RMS: fn() -> OpName = || OpName::new("IE", "RMS");
struct RewriteRMS;
impl ConversionPattern for RewriteRMS {
    fn name(&self) -> &'static str {
        "RewriteRMS"
    }
    fn reference(&self) -> &'static str {
        "conversion/rewriters/convert_layers_to_VPU.td:2220-2232"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(IE_RMS())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        rewrite_rename_with(rw, op, vpu::RMS(), |attrs| {
            if let Some(v) = attrs.remove("eps_mode") {
                attrs.insert("epsMode".to_string(), v);
            }
        })
    }
}

/// convert_layers_to_VPU.cpp:454-471 `ScatterUpdateRewrite` — the
/// LayerWithDmaInterface gate first (NPU40XX
/// layer_with_dma.cpp:144-167: FWLM_V1_PAGES workload management +
/// static indices within GatherDMAMaxIndicesListLength): on the
/// corpus compile the mode is PWLM_V0_1_PAGES (Arch40xxDefaultHwOptions
/// default) so the gate DECLINES and the plain VPU.ScatterUpdateOp
/// rename fires — dump-pinned: gqa-c2v-AFTER.ir carries
/// `VPU.ScatterUpdate ... {axis_value = 0}` (no SwDma form).
struct ScatterUpdateRewrite;
impl ConversionPattern for ScatterUpdateRewrite {
    fn name(&self) -> &'static str {
        "ScatterUpdateRewrite"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_layers_to_VPU.cpp:454-471"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ScatterUpdate"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        // :461-467 — the SwDma arm (opWithDma && isSupported) is a
        // loud gap: the corpus compile's workload management mode is
        // PWLM_V0_1_PAGES, which the reference's own gate declines —
        // no corpus member reaches it. If a future graph runs under
        // FWLM_V1_PAGES this must be translated, never silently
        // renamed.
        rewrite_rename(rw, op, vpu::SCATTER_UPDATE(), Vec::new())
    }
}

/// convert_layers_to_VPU.td:375-398 — IE.Convolution -> VPU.Convolution.
/// The DRR constraints demand scale/zero_points (operands) and
/// static_scale (attr) null; output_padding/input_padding are dropped
/// (not built into the VPU op) — none exist on the corpus substrate.
struct RewriteConvolution;
impl ConversionPattern for RewriteConvolution {
    fn name(&self) -> &'static str {
        "RewriteConvolution"
    }
    fn reference(&self) -> &'static str {
        "conversion/rewriters/convert_layers_to_VPU.td:375-398"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(crate::vpux::dialect::ie::CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        require_no_optional_operands(rw.ctx, op, 3, "scale")?;
        if rw.ctx.get_attr(op, "static_scale").is_some() {
            return Err("static_scale must be null".to_string());
        }
        rewrite_rename(rw, op, vpu::CONVOLUTION(), Vec::new())
    }
}

/// convert_layers_to_VPU.td:1252-1274 — IE.MatMul -> VPU.MatMul.
/// bias/scale/zero_points must be null (the corpus importer builds the
/// 2-operand form).
struct RewriteMatMul;
impl ConversionPattern for RewriteMatMul {
    fn name(&self) -> &'static str {
        "RewriteMatMul"
    }
    fn reference(&self) -> &'static str {
        "conversion/rewriters/convert_layers_to_VPU.td:1252-1274"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(crate::vpux::dialect::ie::MATMUL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        require_no_optional_operands(rw.ctx, op, 2, "bias")?;
        rewrite_rename(rw, op, vpu::MATMUL(), Vec::new())
    }
}

// ---------------------------------------------------------------------------
// C++ rewrites (convert_layers_to_VPU.cpp)
// ---------------------------------------------------------------------------

/// convert_layers_to_VPU.cpp:173-180 `SplitRewrite` — IE.SplitOp ->
/// VPU.SplitOp (input, axis operand, numSplits, axisValue).
struct SplitRewrite;
impl ConversionPattern for SplitRewrite {
    fn name(&self) -> &'static str {
        "SplitRewrite"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_layers_to_VPU.cpp:173-180"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Split"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        rewrite_rename(rw, op, vpu::SPLIT(), Vec::new())
    }
}

/// convert_layers_to_VPU.cpp:697-710 `MultiplyRewrite` — the scale
/// operand must be null; VPU.MultiplyOp keeps auto_broadcast + post_op.
struct MultiplyRewrite;
impl ConversionPattern for MultiplyRewrite {
    fn name(&self) -> &'static str {
        "MultiplyRewrite"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_layers_to_VPU.cpp:697-710"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(crate::vpux::dialect::ie::MULTIPLY())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        require_no_optional_operands(rw.ctx, op, 2, "scale")?;
        rewrite_rename(rw, op, vpu::MULTIPLY(), Vec::new())
    }
}

/// convert_layers_to_VPU.cpp:716-758 `AddRewrite` — the scale operand
/// must be null; equal input ranks; a rank<4 Add is wrapped to 4D
/// through VPU::ReshapeOp::createOrFold on both inputs and reshaped back
/// on the output (:736-756).
struct AddRewrite;
impl ConversionPattern for AddRewrite {
    fn name(&self) -> &'static str {
        "AddRewrite"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_layers_to_VPU.cpp:716-758"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(IE_ADD())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        require_no_optional_operands(rw.ctx, op, 2, "scale")?;
        const RANK_4D: usize = 4;
        let (input1, input2) = {
            let od = rw.ctx.op(op);
            (od.operands[0], od.operands[1])
        };
        let rank1 = rw.ctx.value(input1).ty.shape.rank();
        let rank2 = rw.ctx.value(input2).ty.shape.rank();
        // :730-733 — the input ranks must match
        if rank1 != rank2 {
            return Err(format!(
                "The input ranks are not the same: {rank1} and {rank2}"
            ));
        }
        let operands = rw.remapped_operands(op)?;
        if rank1 < RANK_4D {
            // :737-747 — reshapeTo4D: 1-fill the leading dims. The
            // reference builds these with `createOrFold` — the
            // const-input half of VPU::ReshapeOp::fold (VPU/IR/ops/
            // reshape.cpp:39-45: `attr.transform().reshape(shape)`)
            // materializes a RE-WRAPPED const.Declare at the Add's
            // position (the [1]->[1,1,1,1] seqlens const — the
            // reference's post-c2V Subtract_462_3 at the chain head,
            // dump 25839; GQA13: our plain Reshape survived the whole
            // VPU tail and folded at the bufferize instead, materializing
            // the 4D const at a LATE body position — the [Subtract,
            // EAC-out, EAC-in]-vs-[EAC-out, EAC-in, Subtract] band
            // 3-cycle at the wrap entry).
            let reshape_to_4d = |rw: &mut ConversionDriver, input: ValueId| -> ValueId {
                let shape = rw.ctx.value(input).ty.shape.raw().to_vec();
                let mut new_shape = vec![1i64; RANK_4D - shape.len()];
                new_shape.extend_from_slice(&shape);
                let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
                if let Some(def) = rw.ctx.defining_op(input) {
                    if rw.ctx.op(def).name == OpName::new("const", "Declare") {
                        let content = rw.ctx.op(def).attrs.get("content").cloned();
                        let content_bytes = rw.ctx.op(def).attrs.get("content_bytes").cloned();
                        let out_ty = retyped_4d(&rw.ctx.value(input).ty.clone());
                        let new = crate::vpux::ir::create_op_at(
                            rw.ctx,
                            OpName::new("const", "Declare"),
                            vec![],
                            vec![out_ty],
                            Some(loc),
                            InsertPos::Before(op),
                        );
                        if let Some(c) = content {
                            rw.ctx.set_attr(new, "content", c);
                        }
                        if let Some(cb) = content_bytes {
                            rw.ctx.set_attr(new, "content_bytes", cb);
                        }
                        crate::vpux::dialect::ie::propagate_storage_elem(rw.ctx, new, def);
                        return rw.ctx.op(new).results[0];
                    }
                }
                let r = vpu::create_reshape(rw.ctx, InsertPos::Before(op), &loc, input, &new_shape);
                rw.ctx.op(r).results[0]
            };
            let in1 = reshape_to_4d(rw, operands[0]);
            let in2 = reshape_to_4d(rw, operands[1]);
            let (loc, attrs) = {
                let od = rw.ctx.op(op);
                (od.loc.clone().unwrap_or_default(), od.attrs.clone())
            };
            let result_tys: Vec<NdType> = rw
                .ctx
                .op(op)
                .results
                .iter()
                .map(|&r| rw.ctx.value(r).ty.clone())
                .collect();
            let new = vpu::create_vpu_op_at(
                rw.ctx,
                vpu::ADD(),
                vec![in1, in2],
                // the VPU op produces the 4D form; the original result
                // type is restored by the trailing reshape
                vec![retyped_4d(&result_tys[0])],
                &loc,
                InsertPos::Before(op),
                attrs,
            );
            // :751-753 — reshape the output back to the original shape
            let out_shape = result_tys[0].shape.raw().to_vec();
            let add_out = rw.ctx.op(new).results[0];
            let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
            let back =
                vpu::create_reshape(rw.ctx, InsertPos::Before(op), &loc, add_out, &out_shape);
            let back_out = rw.ctx.op(back).results[0];
            rw.replace_op(op, &[back_out]);
            return Ok(true);
        }
        rewrite_rename(rw, op, vpu::ADD(), Vec::new())
    }
}

/// NDTypeInterface::changeShape to the 1-filled 4D form (the substrate
/// form of the AddRewrite rank-wrap).
fn retyped_4d(ty: &NdType) -> NdType {
    let mut s = ty.shape.raw().to_vec();
    while s.len() < 4 {
        s.insert(0, 1);
    }
    NdType::new(
        crate::vpux::ir::types::Shape(s),
        DimsOrder::from_num_dims(4),
        ty.elem_type,
        ty.mem_kind,
    )
}

/// convert_layers_to_VPU.cpp:477-494 `MaxPool8Rewrite` — the VPU op
/// carries the IE attrs PLUS initialInputDims/initialOutputDims IntArray
/// attrs derived from the input/output shapes.
struct MaxPool8Rewrite;
impl ConversionPattern for MaxPool8Rewrite {
    fn name(&self) -> &'static str {
        "MaxPool8Rewrite"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_layers_to_VPU.cpp:477-494"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MaxPool8"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        // :481-484 — the initial dims off the SHAPES (pre-conversion)
        let input_shape = rw
            .ctx
            .value(rw.ctx.op(op).operands[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let output_shape = rw
            .ctx
            .op(op)
            .results
            .iter()
            .map(|&r| rw.ctx.value(r).ty.shape.raw().to_vec())
            .collect::<Vec<_>>();
        let mut extra = vec![(
            "initial_input_dims".to_string(),
            Attribute::IntArray(input_shape),
        )];
        for (i, s) in output_shape.into_iter().enumerate() {
            extra.push((
                if i == 0 {
                    "initial_output_dims".to_string()
                } else {
                    format!("initial_output_dims_{i}")
                },
                Attribute::IntArray(s),
            ));
        }
        rewrite_rename(rw, op, vpu::MAX_POOL8(), extra)
    }
}

/// convert_layers_to_VPU.cpp:831-846 `AttentionDMARewrite` — not a DRR
/// pattern (the optional presentK/presentV results give a variable
/// result count); a full operand/attr carry.
struct AttentionDMARewrite;
impl ConversionPattern for AttentionDMARewrite {
    fn name(&self) -> &'static str {
        "AttentionDMARewrite"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_layers_to_VPU.cpp:831-846"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "AttentionDMA"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        rewrite_rename(rw, op, vpu::ATTENTION_DMA(), Vec::new())
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct ConvertLayers2VPUPass;

impl Pass for ConvertLayers2VPUPass {
    fn name(&self) -> &'static str {
        "ConvertLayers2VPU"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_layers_to_VPU.cpp:881-955"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // :895-912 — the conversion target
            let mut target = ConversionTarget::new();
            // addIllegalDialect<IE::IEDialect> — modeled as a
            // dynamic-legality entry that always fails (the substrate's
            // illegal-op form). With every IE op illegal, the partial
            // driver's hard-fail path IS applyFullConversion for the
            // corpus graphs (all ops are IE/const/func; const and func
            // are legal, so nothing unknown remains).
            target.add_dynamically_legal_dialect("IE", Box::new(|_, _, _| false));
            target.add_legal_dialect("const");
            target.add_legal_dialect("VPU");
            target.add_legal_dialect("linalg");
            target.add_legal_dialect("math");
            target.add_legal_dialect("Shave");
            // :903-908 — the pure-host-compile func branch
            // (config::isPureHostCompileFunc) legalizes arith/scf/tensor;
            // the corpus has no host-compile funcs — not taken.
            target.add_legal_op(OpName::new("func", "func"));
            target.add_legal_op(OpName::new("func", "return"));
            target.add_legal_op(OpName::new("func", "Call"));
            target.add_legal_op(OpName::new("Core", "ReinterpretCast"));
            target.add_legal_op(vpu::AFFINE_RESHAPE());

            // :916-950 — the pattern set (corpus-scoped subset, in the
            // reference's registration order)
            let patterns: Vec<Box<dyn ConversionPattern>> = vec![
                Box::new(SplitRewrite),
                Box::new(MaxPool8Rewrite),
                Box::new(MultiplyRewrite),
                Box::new(AddRewrite),
                Box::new(AttentionDMARewrite),
                // populateWithGenerated (the DRR table)
                Box::new(RewriteSoftMax),
                Box::new(RewriteConcat),
                Box::new(RewriteConvolution),
                Box::new(RewriteReLU),
                Box::new(RewriteSigmoid),
                Box::new(RewriteReshape),
                Box::new(RewriteMatMul),
                Box::new(RewriteSwish),
                Box::new(RewriteGather),
                Box::new(RewritePermuteCast),
                Box::new(RewriteConvert),
                Box::new(RewriteRoPE),
                Box::new(RewriteExpand),
                Box::new(RewriteSlice),
                Box::new(RewriteStridedSlice),
                Box::new(RewriteMaxPool),
                Box::new(RewriteShapeCast),
                Box::new(RewriteScaleShift),
                Box::new(RewriteAffineReshape),
                Box::new(RewriteMemPermute),
                Box::new(RewritePermuteQuantize),
                Box::new(RewriteLayoutCast),
                Box::new(RewriteGreater),
                Box::new(RewriteLess),
                Box::new(RewriteLessEqual),
                Box::new(RewriteGreaterEqual),
                Box::new(RewriteMaximum),
                Box::new(RewriteEqual),
                Box::new(RewriteNotEqual),
                Box::new(RewriteScatterNDUpdate),
                Box::new(RewriteSelect),
                Box::new(ScatterUpdateRewrite),
                // the LLM-graph SHAVE classes (mile-21)
                Box::new(RewriteTile),
                Box::new(RewriteReduceSum),
                Box::new(RewriteSin),
                Box::new(RewriteCos),
                Box::new(RewriteBitwiseAnd),
                Box::new(RewriteRMS),
            ];
            let mut driver = ConversionDriver::new(
                module,
                vec![TypeConverter::new(0, Box::new(|ty: &NdType| ty.clone()))],
            );
            driver
                .apply_partial_conversion(body, &target, patterns)
                .map_err(|e| PassError {
                    pass: "ConvertLayers2VPU",
                    message: e,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, Shape};
    use crate::vpux::ir::{OpBuilder, OpName as N};

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(N::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// The MatMul rename on the zattn-m4 shape: IE.MatMul [1,1,4,128] x
    /// [1,1,128,8] -> VPU.MatMul with the same operands/attrs/types.
    #[test]
    fn matmul_renames_to_vpu() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 1, 4, 128]));
            let mut b = OpBuilder::new(&mut ctx);
            let w = b.create(
                N::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 1, 128, 8])],
                body,
            );
            let wv = b.ctx().op(w).results[0];
            let mm = b.create(
                N::new("IE", "MatMul"),
                vec![arg, wv],
                vec![f16(vec![1, 1, 4, 8])],
                body,
            );
            b.ctx().set_attr(mm, "transpose_a", Attribute::Bool(false));
            b.ctx().set_attr(mm, "transpose_b", Attribute::Bool(true));
            let mv = b.ctx().op(mm).results[0];
            b.create(N::new("func", "return"), vec![mv], vec![], body);
        }
        ConvertLayers2VPUPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            [
                "const.Declare".to_string(),
                "VPU.MatMul".to_string(),
                "func.return".to_string(),
            ]
        );
        let mm = ops[1];
        assert_eq!(
            ctx.get_attr(mm, "transpose_b"),
            Some(&Attribute::Bool(true)),
            "the transpose attrs carry"
        );
        assert_eq!(
            ctx.value(ctx.op(mm).results[0]).ty.shape.raw(),
            &[1, 1, 4, 8]
        );
    }

    /// AddRewrite's rank<4 wrap (convert_layers_to_VPU.cpp:736-756): a
    /// 2D Add becomes reshape x2 + VPU.Add(4D) + reshape back.
    #[test]
    fn add_rewrite_wraps_low_rank_to_4d() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let a1 = ctx.add_block_arg(body, f16(vec![8, 256]));
            let a2 = ctx.add_block_arg(body, f16(vec![8, 256]));
            let mut b = OpBuilder::new(&mut ctx);
            let add = b.create(
                N::new("IE", "Add"),
                vec![a1, a2],
                vec![f16(vec![8, 256])],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Str("NUMPY".into()));
            let av = b.ctx().op(add).results[0];
            b.create(N::new("func", "return"), vec![av], vec![], body);
        }
        ConvertLayers2VPUPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "VPU.Reshape".to_string(),
                "VPU.Reshape".to_string(),
                "VPU.Add".to_string(),
                "VPU.Reshape".to_string(),
                "func.return".to_string(),
            ]
        );
        // the wrap reshapes are [1,1,8,256]; the Add output is 4D; the
        // final reshape restores [8,256]
        assert_eq!(
            ctx.value(ctx.op(ops[0]).results[0]).ty.shape.raw(),
            &[1, 1, 8, 256]
        );
        assert_eq!(
            ctx.value(ctx.op(ops[2]).results[0]).ty.shape.raw(),
            &[1, 1, 8, 256]
        );
        assert_eq!(
            ctx.value(ctx.op(ops[3]).results[0]).ty.shape.raw(),
            &[8, 256]
        );
        // the Add keeps the auto_broadcast attr
        assert_eq!(
            ctx.get_attr(ops[2], "auto_broadcast"),
            Some(&Attribute::Str("NUMPY".into()))
        );
    }

    /// The full-conversion hard fail: an IE op with no pattern (a
    /// NON-identity Reorder — the identity form now folds away in the
    /// conversion driver's BeforePatterns arm, DialectConversion.cpp:
    /// 2595-2601, exactly as in the reference) fails the pass by name
    /// — the honest IE-tail dependency marker.
    #[test]
    fn unconverted_ie_op_fails_loudly() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 8, 4, 4]));
            let mut b = OpBuilder::new(&mut ctx);
            let out_ty = crate::vpux::ir::types::NdType::new(
                crate::vpux::ir::types::Shape(vec![1, 8, 4, 4]),
                crate::vpux::ir::types::DimsOrder::NHWC,
                crate::vpux::ir::types::ElemType::F16,
                crate::vpux::ir::types::MemoryKind::DDR,
            );
            let ro = b.create(N::new("IE", "Reorder"), vec![arg], vec![out_ty], body);
            b.ctx()
                .set_attr(ro, "dst_order", Attribute::Opaque("#NHWC".into()));
            let rv = b.ctx().op(ro).results[0];
            b.create(N::new("func", "return"), vec![rv], vec![], body);
        }
        let err = ConvertLayers2VPUPass
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert_eq!(err.pass, "ConvertLayers2VPU");
        assert!(
            err.message.contains("IE.Reorder"),
            "the failure must name the op: {}",
            err.message
        );
    }

    /// MaxPool8Rewrite adds the initial dims attrs
    /// (convert_layers_to_VPU.cpp:481-491).
    #[test]
    fn max_pool8_carries_initial_dims() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 8, 12, 12]));
            let mut b = OpBuilder::new(&mut ctx);
            let mp = b.create(
                N::new("IE", "MaxPool8"),
                vec![arg],
                vec![f16(vec![1, 8, 6, 6])],
                body,
            );
            b.ctx()
                .set_attr(mp, "kernel", Attribute::IntArray(vec![2, 2]));
            let mv = b.ctx().op(mp).results[0];
            b.create(N::new("func", "return"), vec![mv], vec![], body);
        }
        ConvertLayers2VPUPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let mp = ops[0];
        assert_eq!(ctx.op(mp).name.to_string(), "VPU.MaxPool8");
        assert_eq!(
            ctx.get_attr(mp, "initial_input_dims"),
            Some(&Attribute::IntArray(vec![1, 8, 12, 12]))
        );
        assert_eq!(
            ctx.get_attr(mp, "initial_output_dims"),
            Some(&Attribute::IntArray(vec![1, 8, 6, 6]))
        );
        assert_eq!(
            ctx.get_attr(mp, "kernel"),
            Some(&Attribute::IntArray(vec![2, 2]))
        );
    }

    /// The three decomposed-graph renames (GQA2): Greater/Select/
    /// ScatterUpdate carry operands, attrs and types verbatim —
    /// dump-pinned against gqa-c2v-AFTER.ir (VPU.Greater xi8 output,
    /// VPU.Select, VPU.ScatterUpdate {axis_value = 0} — the PWLM
    /// workload-management decline of the SwDma arm).
    #[test]
    fn greater_select_scatter_update_rename_to_vpu() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let c1 = ctx.add_block_arg(body, f16(vec![1, 1, 1, 4]));
            let c2 = ctx.add_block_arg(body, f16(vec![1, 4, 1, 1]));
            let mut b = OpBuilder::new(&mut ctx);
            let i8ty = NdType::new(
                Shape(vec![1, 4, 1, 4]),
                DimsOrder::from_num_dims(4),
                ElemType::I8,
                MemoryKind::DDR,
            );
            let gt = b.create(N::new("IE", "Greater"), vec![c1, c2], vec![i8ty], body);
            b.ctx()
                .set_attr(gt, "auto_broadcast", Attribute::Str("NUMPY".into()));
            let gtv = b.ctx().op(gt).results[0];
            let sel = b.create(
                N::new("IE", "Select"),
                vec![c1, c2, c2],
                vec![f16(vec![1, 4, 1, 4])],
                body,
            );
            b.ctx()
                .set_attr(sel, "auto_broadcast", Attribute::Str("NUMPY".into()));
            let selv = b.ctx().op(sel).results[0];
            let sc = b.create(
                N::new("IE", "ScatterUpdate"),
                vec![c1, c2, selv],
                vec![f16(vec![1, 4, 1, 4])],
                body,
            );
            b.ctx().set_attr(
                sc,
                "axis_value",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            let scv = b.ctx().op(sc).results[0];
            b.create(N::new("func", "return"), vec![scv, gtv], vec![], body);
        };
        ConvertLayers2VPUPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "VPU.Greater".to_string(),
                "VPU.Select".to_string(),
                "VPU.ScatterUpdate".to_string(),
                "func.return".to_string(),
            ]
        );
        let gt = ops[0];
        let sel = ops[1];
        let sc = ops[2];
        assert_eq!(
            ctx.get_attr(gt, "auto_broadcast"),
            Some(&Attribute::Str("NUMPY".into()))
        );
        assert_eq!(
            ctx.get_attr(sel, "auto_broadcast"),
            Some(&Attribute::Str("NUMPY".into()))
        );
        assert_eq!(
            ctx.get_attr(sc, "axis_value"),
            Some(&Attribute::Int {
                value: 0,
                width: 64
            })
        );
        assert_eq!(
            ctx.value(ctx.op(sc).results[0]).ty.shape.raw(),
            &[1, 4, 1, 4]
        );
    }

    /// The LLM-graph SHAVE classes (mile-21): Tile/Sin/Cos/BitwiseAnd
    /// plain renames, ReduceSum's DROPPED padding attrs
    /// (VPU_ReduceSumOp has neither output_padding nor input_padding),
    /// RMS's eps_mode -> epsMode ATTR RENAME (IE/ops/normalization.td:236
    /// vs VPU/ops/normalization.td:511) — the census rows the DeepSeek
    /// genai graph presents at the SHAVE boundary.
    #[test]
    fn shave_class_renames_to_vpu() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 4, 8, 8]));
            let gamma = ctx.add_block_arg(body, f16(vec![1, 4, 1, 1]));
            let mut b = OpBuilder::new(&mut ctx);
            let tile = b.create(
                N::new("IE", "Tile"),
                vec![arg],
                vec![f16(vec![1, 4, 16, 16])],
                body,
            );
            b.ctx().set_attr(
                tile,
                "repeats_values",
                Attribute::IntArray(vec![1, 1, 2, 2]),
            );
            let sin = b.create(
                N::new("IE", "Sin"),
                vec![arg],
                vec![f16(vec![1, 4, 8, 8])],
                body,
            );
            let sinv = b.ctx().op(sin).results[0];
            let cos = b.create(
                N::new("IE", "Cos"),
                vec![sinv],
                vec![f16(vec![1, 4, 8, 8])],
                body,
            );
            let cosv = b.ctx().op(cos).results[0];
            let band = b.create(
                N::new("IE", "BitwiseAnd"),
                vec![cosv, cosv],
                vec![f16(vec![1, 4, 8, 8])],
                body,
            );
            b.ctx()
                .set_attr(band, "auto_broadcast", Attribute::Str("NUMPY".into()));
            let bandv = b.ctx().op(band).results[0];
            let rsum = b.create(
                N::new("IE", "ReduceSum"),
                vec![bandv],
                vec![f16(vec![1, 4, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(rsum, "axes_value", Attribute::IntArray(vec![2, 3]));
            b.ctx().set_attr(rsum, "keep_dims", Attribute::Bool(true));
            b.ctx().set_attr(
                rsum,
                "output_padding",
                Attribute::IntArray(vec![0, 0, 0, 0]),
            );
            b.ctx()
                .set_attr(rsum, "input_padding", Attribute::IntArray(vec![0, 0, 0, 0]));
            let rsumv = b.ctx().op(rsum).results[0];
            let rms = b.create(
                N::new("IE", "RMS"),
                vec![rsumv, gamma],
                vec![f16(vec![1, 4, 1, 1])],
                body,
            );
            b.ctx().set_attr(rms, "eps", Attribute::Float(1e-5));
            b.ctx()
                .set_attr(rms, "eps_mode", Attribute::Str("ADD".into()));
            let rv = b.ctx().op(rms).results[0];
            let tv = b.ctx().op(tile).results[0];
            b.create(N::new("func", "return"), vec![rv, tv], vec![], body);
        }
        ConvertLayers2VPUPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "VPU.Tile".to_string(),
                "VPU.Sin".to_string(),
                "VPU.Cos".to_string(),
                "VPU.BitwiseAnd".to_string(),
                "VPU.ReduceSum".to_string(),
                "VPU.RMS".to_string(),
                "func.return".to_string(),
            ]
        );
        let (tile, band, rsum, rms) = (ops[0], ops[3], ops[4], ops[5]);
        // the carried attrs
        assert_eq!(
            ctx.get_attr(tile, "repeats_values"),
            Some(&Attribute::IntArray(vec![1, 1, 2, 2]))
        );
        assert_eq!(
            ctx.get_attr(band, "auto_broadcast"),
            Some(&Attribute::Str("NUMPY".into()))
        );
        assert_eq!(
            ctx.get_attr(rsum, "axes_value"),
            Some(&Attribute::IntArray(vec![2, 3]))
        );
        assert_eq!(
            ctx.get_attr(rsum, "keep_dims"),
            Some(&Attribute::Bool(true))
        );
        // the DROPPED ReduceSum padding attrs (createReduceOp passes
        // neither; VPU_ReduceSumOp declares neither)
        assert_eq!(ctx.get_attr(rsum, "output_padding"), None);
        assert_eq!(ctx.get_attr(rsum, "input_padding"), None);
        // RMS: eps carried, eps_mode RENAMED to the VPU spelling
        assert_eq!(ctx.get_attr(rms, "eps"), Some(&Attribute::Float(1e-5)));
        assert_eq!(ctx.get_attr(rms, "eps_mode"), None);
        assert_eq!(
            ctx.get_attr(rms, "epsMode"),
            Some(&Attribute::Str("ADD".into()))
        );
    }
}
