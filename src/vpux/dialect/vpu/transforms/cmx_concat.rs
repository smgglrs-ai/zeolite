//! VPU.CMXConcat — dialect/VPU/transforms/passes/cmx_concat.cpp
//! (1698 l), 1:1 (the MILE-26 LLM-graph firing form).
//!
//! The Concat-rooted CMX mover: single-axis Concats whose inputs are
//! Copy(CMX→DDR) outputs of NCE ops (or block args/consts) and whose
//! consumers are NCE ops (directly or through a DPU-splittable
//! Slice→Copy chain) are moved into CMX — the input copies bypassed
//! (the Concat reads the NCE results directly), the output copies
//! bypassed, the Concat result retyped `CMX_NN`; when the output
//! pattern does NOT match, the input-only arm (`isInputConcatOnly`)
//! inserts ONE Copy(CMX→orig-space) after the Concat instead.
//!
//! MILE-26 LLM-graph state (dump-pinned, ds26-cmxconcat-before.ir +
//! the CMXConcat AFTER section of ds26-concat-after.ir):
//! **103 of the 246 surviving Concats are retyped CMX** — 84 via the
//! input-only arm (the q_proj-style FOV-extension Concats over the
//! tiled conv outputs: 12+ N-concat inputs each, users a
//! PermuteCast/ShapeCast viewlike chain — no Copy user, so the output
//! pattern declines and `inputConcatOnlyMeetRequirement`'s
//! outer-mem-dim arm passes), 19 via the full output pattern. Net
//! census delta: **+84 VPU.Copy** (84 inserted CMX→DDR copies; the
//! bypassed input/output copies are left DEAD for the member-67
//! canonicalizer — the reference pass never erases, the −3042
//! member-67 erasure is the dead-copy DCE + the Copy-pair folds).
//!
//! Recorded judgments (the 1-tile substrate):
//! - the distributed/multi-cluster arms (`isDistributedType`,
//!   `getConcatDistributedType`, `DistributedCastOp`, the
//!   SEGMENTED/OVERLAPPED compatibility walks) are UNREACHABLE at 1
//!   tile — MultiClusterStrategyAssignment is a no-op, no
//!   DistributedTensorType exists (the same judgment as
//!   AdjustMemorySpace). They are documented, not translated.
//! - `VFLoopAnalysis` — TRANSLATED (the LFM prefill's windowed band):
//!   the VfTiling clones carry `vf_loop_index`/`vf_loop_tile_index`,
//!   so `areAllInputsFromSameVFLoop` fires on the VF-windowed Concats
//!   and `vfParentsFitInCMX` (:584-686) decides them. The
//!   `getTilesForVFLoop == nullptr` decline (:1029-1035) is kept 1:1
//!   (dead on the reachable forms — the parts' NCE producers are
//!   themselves collected, so the map always has the loop).
//! - `insertNCEOperation` (the identity-AveragePool insertion for
//!   NCE results with non-Copy users, :760-868) — dump-proven ABSENT
//!   on this graph (the exit census's NCE.AveragePool count is 224,
//!   unchanged from the member-63 entry): every fired Concat's NCE
//!   producers have only-Copy users. The flag is computed 1:1; a
//!   firing errors LOUDLY (the PPE-config plumbing is the recorded
//!   follow-up).
//! - the effective CMX (`getTotalCMXSize`, attributes.cpp:147-160) is
//!   the trace-pinned 1,471,472 B — the same value the mile-25
//!   tiling thresholds resolve against.

use crate::vpux::dialect::vpu::transforms::pipelines::NCE_INTERFACE_OPS;
use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};
use std::collections::{BTreeMap, HashSet};

const PASS: &str = "VPU.CMXConcat";

/// attributes.cpp:147-160 `getTotalCMXSize` — the trace-pinned
/// effective CMX on the golden NPU40XX config for THIS graph (see the
/// module docs; the same constant as tiling_strategy_assignment.rs).
const TOTAL_CMX_SIZE: i64 = 1_471_472;

/// nce_invariant.hpp:35 `VPU::VPU_CHANNEL_ALIGNMENT`.
const VPU_CHANNEL_ALIGNMENT: i64 = 16;

/// nce_invariant.hpp:41 `VPU_DIMENSION_LIMIT`.
const VPU_DIMENSION_LIMIT: i64 = 8192;

/// tiling.hpp:35 `FRAGMENTATION_AVOID_RATIO_MAX_PIPELINING`.
const FRAGMENTATION_AVOID_RATIO_MAX_PIPELINING: f64 = 0.85;

/// manual_strategy_utils.hpp:49-50 — the VF-loop attrs.
const VF_LOOP_INDEX_ATTR: &str = "vf_loop_index";
const VF_LOOP_TILE_INDEX_ATTR: &str = "vf_loop_tile_index";

/// vertical_fusion_utils.hpp:16 — `VPU::isInPlace` = "is_inplace".
const IS_INPLACE_ATTR: &str = "is_inplace";

/// The VPU dialect's `ViewLikeOpInterface` attach list (tblgen
/// data_movement/data_type/internal/shape_manipulation/specialized
/// .td): Concat, Slice, Split, QuantizeCast, DistributedCast,
/// UnrolledType, AffineReshape, Reshape, ShapeCast, Squeeze,
/// Unsqueeze, LayoutCast, PermuteCast.
fn is_viewlike_op(name: &OpName) -> bool {
    name.dialect == "VPU"
        && matches!(
            name.op.as_str(),
            "Concat"
                | "Slice"
                | "Split"
                | "QuantizeCast"
                | "DistributedCast"
                | "UnrolledType"
                | "AffineReshape"
                | "Reshape"
                | "Squeeze"
                | "Unsqueeze"
                | "ShapeCast"
                | "LayoutCast"
                | "PermuteCast"
        )
}

fn is_nce_op(name: &OpName) -> bool {
    name.dialect == "VPU" && NCE_INTERFACE_OPS.contains(&name.op.as_str())
}

fn value_users(ctx: &IrContext, v: ValueId) -> Vec<OpId> {
    let mut ops: Vec<OpId> = ctx.value(v).uses.iter().map(|u| u.op).collect();
    // LEVER 3: sort by the creation ordinal, not the slot id — the
    // id-order determinism shim must survive arena slot recycling
    ops.sort_by_key(|o| ctx.op_serial(*o));
    ops.dedup();
    ops
}

fn op_has_one_use(ctx: &IrContext, op: OpId) -> bool {
    ctx.op(op)
        .results
        .iter()
        .all(|&r| ctx.value(r).uses.len() == 1)
}

fn is_copy_op(ctx: &IrContext, op: Option<OpId>) -> bool {
    op.map(|o| ctx.op(o).name == OpName::new("VPU", "Copy"))
        .unwrap_or(false)
}

fn concat_offset_rows(ctx: &IrContext, op: OpId, rank: usize) -> Option<Vec<Vec<i64>>> {
    let flat = ctx.get_attr(op, "static_offsets")?.as_int_array()?.to_vec();
    if flat.len() % rank != 0 {
        return None;
    }
    Some(flat.chunks(rank).map(|r| r.to_vec()).collect())
}

/// :1503-1536 `isPotentialCMXConcat`.
fn is_potential_cmx_concat(ctx: &IrContext, concat: OpId) -> bool {
    let out_ty = ctx.value_type(ctx.op(concat).results[0]).clone();
    // :1505-1508 — 5D shapes decline
    if out_ty.shape.raw().len() == 5 {
        return false;
    }
    // :1510-1518 — a func.return user declines
    let has_return_user = value_users(ctx, ctx.op(concat).results[0])
        .iter()
        .any(|&u| ctx.op(u).name == OpName::new("func", "return"));
    if has_return_user {
        return false;
    }
    // :1528-1531 — no static offsets at all: potential
    let rank = out_ty.shape.raw().len();
    let Some(rows) = concat_offset_rows(ctx, concat, rank) else {
        return true;
    };
    // :1520-1534 — single-axis only (≤1 non-zero entry per offset row)
    rows.iter()
        .all(|r| r.iter().filter(|&&x| x != 0).count() <= 1)
}

// ---------------------------------------------------------------------------
// The input pattern (:1313-1401 getInputPattern + InputConcatPattern)
// ---------------------------------------------------------------------------

struct InputConcatPart {
    /// the Concat operand value
    value: ValueId,
    /// the Copy(CMX→DDR) feeding the Concat (None for block-arg/const)
    copy_op: Option<OpId>,
    /// the NCE op producing the copied value (None for block-arg/const)
    nce_op: Option<OpId>,
    /// insertNCEOperation flag (:702-717 inputsHaveNotOnlyCopiesUsers)
    insert_nce_ops: bool,
}

struct InputConcatPattern {
    concat: OpId,
    parts: Vec<InputConcatPart>,
}

/// :1318-1335 `getBlockArgOrConstant` — a block argument, a const, or
/// a viewlike chain ending at a block argument.
fn get_block_arg_or_constant(ctx: &IrContext, input: ValueId) -> bool {
    match ctx.defining_op(input) {
        None => return true, // BlockArgument
        Some(op) => {
            if ctx.op(op).name == OpName::new("const", "Declare") {
                return true;
            }
        }
    }
    let mut cur = input;
    while let Some(op) = ctx.defining_op(cur) {
        if !is_viewlike_op(&ctx.op(op).name) {
            return false;
        }
        let next = ctx.op(op).operands[0];
        if ctx.defining_op(next).is_none() {
            return true; // the chain reached a block argument
        }
        cur = next;
    }
    false
}

/// :1313-1401 `getInputPattern` — per input: block-arg/const part, or
/// a Copy whose input is an NCE result.
fn get_input_pattern(ctx: &IrContext, concat: OpId) -> Option<InputConcatPattern> {
    let mut parts = Vec::new();
    let mut nce_inputs: HashSet<ValueId> = HashSet::new();
    for &input in &ctx.op(concat).operands.clone() {
        if get_block_arg_or_constant(ctx, input) {
            parts.push(InputConcatPart {
                value: input,
                copy_op: None,
                nce_op: None,
                insert_nce_ops: false,
            });
            continue;
        }
        // :1337-1342 — a Copy is required
        let copy_op = ctx.defining_op(input);
        if !is_copy_op(ctx, copy_op) {
            return None;
        }
        let copy_op = copy_op.unwrap();
        // the distributed-type NCEPermute/odu-permutation declines
        // (:1347-1379) — unreachable at 1 tile (no distributed types)
        // :1381-1386 — the Copy's input must be an NCE result
        let copy_in = ctx.op(copy_op).operands[0];
        let parent = ctx.defining_op(copy_in);
        let parent_is_nce = parent.map(|p| is_nce_op(&ctx.op(p).name)).unwrap_or(false);
        if !parent_is_nce {
            return None;
        }
        // :1388-1392 — a value feeding the concat twice declines
        if !nce_inputs.insert(input) {
            return None;
        }
        parts.push(InputConcatPart {
            value: input,
            copy_op: Some(copy_op),
            nce_op: parent,
            insert_nce_ops: false,
        });
    }
    // :1394-1399 — at least one NCE input
    if !parts.iter().any(|p| p.nce_op.is_some()) {
        return None;
    }
    Some(InputConcatPattern { concat, parts })
}

/// :549-580 `getConcatSize` + `concatFitsInCMX` — the concat output
/// plus the largest NCE part's operand set must fit CMX ("consts for
/// weights table already exists" — the operand-set walk).
fn concat_fits_in_cmx(ctx: &IrContext, p: &InputConcatPattern, cmx_size: i64) -> bool {
    let concat_size = ctx
        .value_type(ctx.op(p.concat).results[0])
        .total_alloc_size() as i64;
    let mut max_user_size: i64 = 0;
    for part in &p.parts {
        let Some(nce) = part.nce_op else { continue };
        let mut curr: i64 = 0;
        let mut seen: HashSet<ValueId> = HashSet::new();
        for &input in &ctx.op(nce).operands {
            if seen.insert(input) {
                curr += ctx.value_type(input).total_alloc_size() as i64;
            }
        }
        max_user_size = max_user_size.max(curr);
    }
    concat_size + max_user_size <= cmx_size
}

/// :583-601 `areAllInputsFromSameVFLoop` — every part's NCE producer
/// carries both VF-loop attrs with the same index.
fn are_all_inputs_from_same_vf_loop(ctx: &IrContext, p: &InputConcatPattern) -> bool {
    let idx_of = |op: OpId| -> Option<i64> {
        let a = ctx
            .get_attr(op, VF_LOOP_INDEX_ATTR)
            .and_then(|v| v.as_int())?;
        ctx.get_attr(op, VF_LOOP_TILE_INDEX_ATTR)
            .and_then(|v| v.as_int())?;
        Some(a)
    };
    let mut first: Option<i64> = None;
    for part in &p.parts {
        let Some(nce) = part.nce_op else { return false };
        let Some(idx) = idx_of(nce) else { return false };
        match first {
            None => first = Some(idx),
            Some(f) if f == idx => {}
            _ => return false,
        }
    }
    first.is_some()
}

// ---------------------------------------------------------------------------
// The VF arm (:54-91 VFLoopAnalysis + :584-686 vfParentsFitInCMX)
// ---------------------------------------------------------------------------

/// :54-91 `VFLoopAnalysis` — the per-func VF loop membership map
/// `(vfIdx → tileIdx → NCE/SW ops)`, built once over the func body
/// before the Concat walk (the C++ `getAnalysis` builds it lazily and
/// keeps it for the whole pass run; `isInvalidated` only matters
/// between passes). The BTreeMaps reproduce the C++ DenseMap iteration
/// for the identity-hashed small non-negative int keys — ascending
/// index order, so `begin()` is the LOWEST tile index.
struct VfLoopAnalysis {
    vf_ops: BTreeMap<i64, BTreeMap<i64, Vec<OpId>>>,
}

impl VfLoopAnalysis {
    fn new(ctx: &IrContext, body: crate::vpux::ir::BlockId) -> Self {
        let mut vf_ops: BTreeMap<i64, BTreeMap<i64, Vec<OpId>>> = BTreeMap::new();
        for op in ctx.walk_block(body) {
            // :60-65 — both VF-loop attrs required
            let (Some(idx), Some(tile)) = (
                ctx.get_attr(op, VF_LOOP_INDEX_ATTR)
                    .and_then(|v| v.as_int()),
                ctx.get_attr(op, VF_LOOP_TILE_INDEX_ATTR)
                    .and_then(|v| v.as_int()),
            ) else {
                continue;
            };
            // :66-70 — NCE/SW interface ops only (the others are
            // silently skipped — the reference's own behavior)
            if !is_nce_op(&ctx.op(op).name) && !is_sw_op(&ctx.op(op).name) {
                continue;
            }
            vf_ops
                .entry(idx)
                .or_default()
                .entry(tile)
                .or_default()
                .push(op);
        }
        Self { vf_ops }
    }

    /// :74-78 `getTilesForVFLoop` — None when the loop is absent.
    fn get_tiles_for_vf_loop(&self, vf_idx: i64) -> Option<&BTreeMap<i64, Vec<OpId>>> {
        self.vf_ops.get(&vf_idx)
    }
}

/// `VPU::SWOpInterface` (ops_interfaces.td:185-208) — the per-op
/// attach list (activation.td / arithmetic.td / ...). The
/// corpus-scoped subset the substrate's graphs carry — the same
/// family the bufferize SW attach owns (bufferize_sw_ops_interface
/// :341-547); the pinned LFM prefill carrier is the windowed SoftMax.
fn is_sw_op(name: &OpName) -> bool {
    name.dialect == "VPU"
        && matches!(
            name.op.as_str(),
            "MatMul"
                | "RoPE"
                | "Add"
                | "Gather"
                | "AttentionDMA"
                | "Convolution"
                | "MemPermute"
                | "SoftMax"
                | "Swish"
                | "Multiply"
        )
}

/// `NCEOpInterface::getWeightsOperand` — the conv-like models return
/// the filter, the MatMul model the weights (nce_op_interfaces.hpp
/// :62-181); every other member carries the tblgen default `nullptr`
/// (ops_interfaces.td:315-322). The substrate's operand layout: the
/// filter/weights is operand 1 (the ensure_nce_ops_size_requirements
/// convention).
fn get_weights_operand(ctx: &IrContext, op: OpId) -> Option<ValueId> {
    match ctx.op(op).name.op.as_str() {
        "NCE.Convolution"
        | "NCE.CompressConvolution"
        | "NCE.DepthConvolution"
        | "NCE.Interpolate"
        | "NCEGroupConvolution"
        | "NCE.MatMul" => ctx.op(op).operands.get(1).copied(),
        _ => None,
    }
}

/// :593-601 — the op's result feeds the concat through a single-use
/// Copy (its result then lives inside the concat buffer, not as an
/// extra peak allocation).
fn is_concat_input(ctx: &IrContext, op: OpId, concat: OpId) -> bool {
    for r in ctx.op(op).results.clone() {
        for user in value_users(ctx, r) {
            if ctx.op(user).name == OpName::new("VPU", "Copy")
                && ctx.op(user).results.iter().any(|&cr| {
                    let uses = &ctx.value(cr).uses;
                    uses.len() == 1 && uses[0].op == concat
                })
            {
                return true;
            }
        }
    }
    false
}

/// :584-686 `vfParentsFitInCMX` — the VF-loop peak-memory check: the
/// concat output + the loop's shared (non-VF-local) weights + the
/// largest per-tile NCE and SW footprints must fit CMX together.
fn vf_parents_fit_in_cmx(
    ctx: &IrContext,
    p: &InputConcatPattern,
    cmx_size: i64,
    vf_tiles: &BTreeMap<i64, Vec<OpId>>,
) -> bool {
    let concat_output_bytes = ctx
        .value_type(ctx.op(p.concat).results[0])
        .total_alloc_size() as i64;
    let mut shared_weights_bytes: i64 = 0;
    let mut max_sw_op_bytes: i64 = 0;
    let mut max_nce_op_bytes: i64 = 0;

    let vf_idx = ctx
        .get_attr(
            p.parts[0].nce_op.expect("the front part is an NCE op"),
            VF_LOOP_INDEX_ATTR,
        )
        .and_then(|v| v.as_int())
        .expect("the front part carries the VF-loop index (areAllInputsFromSameVFLoop)");

    // :591-610 calcNceOpBytesWithoutWeights
    let calc_nce_op_bytes_without_weights = |op: OpId| -> i64 {
        let weights = get_weights_operand(ctx, op);
        let mut bytes: i64 = 0;
        let mut seen: HashSet<ValueId> = HashSet::new();
        for &input in &ctx.op(op).operands {
            if seen.insert(input) && Some(input) != weights {
                bytes += ctx.value_type(input).total_alloc_size() as i64;
            }
        }
        let is_in_place_op = ctx.get_attr(op, IS_INPLACE_ATTR).is_some();
        let concat_fed = is_concat_input(ctx, op, p.concat);
        if !is_in_place_op && !concat_fed {
            bytes += ctx.value_type(ctx.op(op).results[0]).total_alloc_size() as i64;
        }
        bytes
    };
    // :612-629 calcSWOpBytes — no weights exclusion, no in-place arm
    let calc_sw_op_bytes = |op: OpId| -> i64 {
        let mut bytes: i64 = 0;
        let mut seen: HashSet<ValueId> = HashSet::new();
        for &input in &ctx.op(op).operands {
            if seen.insert(input) {
                bytes += ctx.value_type(input).total_alloc_size() as i64;
            }
        }
        if !is_concat_input(ctx, op, p.concat) {
            bytes += ctx.value_type(ctx.op(op).results[0]).total_alloc_size() as i64;
        }
        bytes
    };
    // :631-641 getTileMaxBytes — NCE ops through the weights-less
    // walk, the rest through the SW walk
    let get_tile_max_bytes = |tile_ops: &[OpId]| -> i64 {
        tile_ops
            .iter()
            .map(|&op| {
                if is_nce_op(&ctx.op(op).name) {
                    calc_nce_op_bytes_without_weights(op)
                } else {
                    calc_sw_op_bytes(op)
                }
            })
            .max()
            .unwrap_or(0)
    };
    // :643-650 findParentBypassViewAndCopyOps — the isPureViewOp
    // family is the VPU ViewLikeOpInterface attach list (the
    // substrate's is_viewlike_op)
    let find_parent_bypass_view_and_copy_ops = |mut operand: ValueId| -> Option<OpId> {
        let mut parent = ctx.defining_op(operand);
        while let Some(op) = parent {
            if is_viewlike_op(&ctx.op(op).name) || ctx.op(op).name == OpName::new("VPU", "Copy") {
                operand = ctx.op(op).operands[0];
                parent = ctx.defining_op(operand);
            } else {
                break;
            }
        }
        parent
    };

    // :652-667 — the shared-weights walk over the FIRST tile (the
    // DenseMap begin = the lowest tile index)
    if let Some(first_tile) = vf_tiles.values().next() {
        for &op in first_tile {
            if !is_nce_op(&ctx.op(op).name) {
                continue;
            }
            let Some(weights) = get_weights_operand(ctx, op) else {
                continue;
            };
            // Exclude weights produced in the same VF region from
            // sharedWeightsBytes — such weights are VF-local and are
            // accounted through the per-tile SW/NCE memory
            if let Some(parent) = find_parent_bypass_view_and_copy_ops(weights) {
                if let Some(parent_idx) = ctx
                    .get_attr(parent, VF_LOOP_INDEX_ATTR)
                    .and_then(|v| v.as_int())
                {
                    if parent_idx == vf_idx {
                        continue;
                    }
                }
            }
            shared_weights_bytes += ctx.value_type(weights).total_alloc_size() as i64;
        }
    }

    // :669-679 — the per-tile maxima
    for tile_ops in vf_tiles.values() {
        let sw: Vec<OpId> = tile_ops
            .iter()
            .copied()
            .filter(|&o| is_sw_op(&ctx.op(o).name))
            .collect();
        max_sw_op_bytes = max_sw_op_bytes.max(get_tile_max_bytes(&sw));
        let nce: Vec<OpId> = tile_ops
            .iter()
            .copied()
            .filter(|&o| is_nce_op(&ctx.op(o).name))
            .collect();
        max_nce_op_bytes = max_nce_op_bytes.max(get_tile_max_bytes(&nce));
    }

    let peak_use_bytes =
        concat_output_bytes + shared_weights_bytes + max_nce_op_bytes + max_sw_op_bytes;
    peak_use_bytes <= cmx_size
}

/// :702-737 `inputsHaveNotOnlyCopiesUsers` — TRUE = complex (decline).
/// The `insertNCEOps` flagging (:716) is recorded per part; a FIRING
/// flag is the loud un-translated boundary on this graph (the
/// identity-AveragePool insertion is dump-proven absent — see the
/// module docs).
fn inputs_have_not_only_copies_users(
    ctx: &IrContext,
    p: &mut InputConcatPattern,
) -> Result<bool, String> {
    for part in &mut p.parts {
        let Some(nce) = part.nce_op else { continue };
        let results = ctx.op(nce).results.clone();
        for r in results {
            for user in value_users(ctx, r) {
                if ctx.op(user).name != OpName::new("VPU", "Copy") {
                    // :709-712 — isSupportedAndBeneficialToInsertNCEOp
                    // (the alignment + i16-quant decline)
                    if !is_supported_and_beneficial_to_insert_nce_op(ctx, part) {
                        return Ok(true);
                    }
                    part.insert_nce_ops = true;
                }
            }
        }
    }
    Ok(false)
}

/// :677-700 `isSupportedAndBeneficialToInsertNCEOp` — the copy's input
/// type must be an aligned activation type; 16-bit-quantized declines.
fn is_supported_and_beneficial_to_insert_nce_op(ctx: &IrContext, part: &InputConcatPart) -> bool {
    let Some(copy) = part.copy_op else {
        return false;
    };
    let in_ty = ctx.value_type(ctx.op(copy).operands[0]).clone();
    // NCEInvariant::isInputActTypeSupported with getAlignment(elem):
    // the channel count (the outermost activation dim... the substrate
    // form: the C dim, 16 for f16/i8, 64 for i4 — nce_invariant.hpp)
    let align = match in_ty.elem_type.bit_width() {
        4 => 64,
        _ => 16,
    };
    let channels = in_ty.shape.raw().get(1).copied().unwrap_or(0);
    if channels % align != 0 {
        return false;
    }
    // :690-697 — SCL does not support 16-bit quantized activations
    if in_ty.elem_type.bit_width() == 16 && in_ty.is_quantized() {
        return false;
    }
    // the multi-cluster DUPLICATED/MULTICASTED decline (:699-706) —
    // unreachable at 1 tile
    true
}

/// :983-993 `areAnyInputsInPlace` — in-place NCEEltwise producers
/// (`getIsInplace` — the `is_inplace` property,
/// vertical_fusion_utils.hpp:16).
fn are_any_inputs_in_place(ctx: &IrContext, p: &InputConcatPattern) -> bool {
    for part in &p.parts {
        let Some(nce) = part.nce_op else { continue };
        if ctx.op(nce).name == OpName::new("VPU", "NCE.Eltwise") {
            if let Some(Attribute::Bool(true)) = ctx.get_attr(nce, IS_INPLACE_ATTR) {
                return true;
            }
        }
    }
    false
}

/// :747-766 `areNCEOutputsAligned` — all but the LAST part's NCE
/// result allocation must be a multiple of 16 bytes.
fn are_nce_outputs_aligned(ctx: &IrContext, p: &InputConcatPattern) -> bool {
    for part in p.parts.iter().take(p.parts.len().saturating_sub(1)) {
        let Some(nce) = part.nce_op else { continue };
        let size = ctx.value_type(ctx.op(nce).results[0]).total_alloc_size() as i64;
        if size % VPU_CHANNEL_ALIGNMENT != 0 {
            return false;
        }
    }
    true
}

/// :1015-1066 `inputPatternCanBeCMXed`.
fn input_pattern_can_be_cmxed(
    ctx: &IrContext,
    p: &mut InputConcatPattern,
    cmx_size: i64,
    vf_analysis: &VfLoopAnalysis,
) -> Result<bool, String> {
    // areDistributionTypesConsistent / isMemConsistentPerCluster:
    // no multi-cluster parts at 1 tile — both true (the VF arm below
    // is the honest attr check)
    // :1028-1046 — the VF-loop CMX fit check (an additional gate: the
    // regular checks below still run on pass)
    if are_all_inputs_from_same_vf_loop(ctx, p) {
        let vf_idx = ctx
            .get_attr(
                p.parts[0].nce_op.expect("the front part is an NCE op"),
                VF_LOOP_INDEX_ATTR,
            )
            .and_then(|v| v.as_int())
            .expect("the front part carries the VF-loop index");
        // :1030-1035 — the loop's tile map is absent: "VF tile
        // includes non-nce op; skipping verifying memory check due to
        // complexity of analysis"
        let Some(vf_tiles) = vf_analysis.get_tiles_for_vf_loop(vf_idx) else {
            return Ok(false);
        };
        // :1037-1044 — the fit gate
        if !vf_parents_fit_in_cmx(ctx, p, cmx_size, vf_tiles) {
            return Ok(false);
        }
    }
    if !concat_fits_in_cmx(ctx, p, cmx_size) {
        return Ok(false);
    }
    if inputs_have_not_only_copies_users(ctx, p)? {
        return Ok(false);
    }
    if p.parts.iter().any(|part| part.insert_nce_ops) {
        return Err(format!(
            "{PASS}: insertNCEOperation fired (an NCE producer has a \
             non-Copy user and the identity-AveragePool insertion is \
             legal) — the PPE-config plumbing of cmx_concat.cpp:760-868 \
             is the recorded un-translated boundary (dump-proven absent \
             on the LLM graph)"
        ));
    }
    if are_any_inputs_in_place(ctx, p) {
        return Ok(false);
    }
    if !are_nce_outputs_aligned(ctx, p) {
        return Ok(false);
    }
    Ok(true)
}

/// :302-360 `inputConcatOnlyMeetRequirement` — the output-pattern-less
/// arm: the concat can still be input-CMX-ed when every consumer copy
/// is compatible or the concat axis is the outer memory dim.
fn input_concat_only_meet_requirement(
    ctx: &IrContext,
    p: &InputConcatPattern,
    cmx_size: i64,
) -> bool {
    let out_ty = ctx.value_type(ctx.op(p.concat).results[0]).clone();
    // :303-309 — the output dims within VPU_DIMENSION_LIMIT
    if out_ty.shape.raw().iter().any(|&d| d > VPU_DIMENSION_LIMIT) {
        return false;
    }
    // :311-314 — the fragmentation-scaled fit
    if !concat_fits_in_cmx(
        ctx,
        p,
        (cmx_size as f64 * FRAGMENTATION_AVOID_RATIO_MAX_PIPELINING) as i64,
    ) {
        return false;
    }
    let new_concat_type = with_mem_kind(&out_ty, MemoryKind::CMX_NN);
    // :317-322 — the target op through one-use viewlike users
    let mut target = p.concat;
    'walk: loop {
        let users = value_users(ctx, ctx.op(target).results[0]);
        if users.len() == 1
            && is_viewlike_op(&ctx.op(users[0]).name)
            && op_has_one_use(ctx, users[0])
        {
            target = users[0];
        } else {
            break 'walk;
        }
    }
    // :324-353 — any Copy user whose output type matches the new
    // concat type (mem shape + mem space; the distributed arm is the
    // 1-tile unreachable)
    for user in value_users(ctx, ctx.op(target).results[0]) {
        if ctx.op(user).name == OpName::new("VPU", "Copy") {
            let dst_ty = ctx.value_type(ctx.op(user).results[0]).clone();
            if new_concat_type.mem_shape() == dst_ty.mem_shape()
                && new_concat_type.mem_kind == dst_ty.mem_kind
            {
                return true;
            }
        }
    }
    // :355-368 — every input single-use and concatenated on the
    // OUTERMOST memory dim (the E#130441 limitation)
    let out_mem_shape = out_ty.mem_shape();
    for part in &p.parts {
        if ctx.value(part.value).uses.len() != 1 {
            return false;
        }
        let in_mem_shape = ctx.value_type(part.value).mem_shape();
        if out_mem_shape.first() == in_mem_shape.first() {
            return false;
        }
    }
    true
}

fn with_mem_kind(ty: &NdType, kind: MemoryKind) -> NdType {
    NdType::new(
        crate::vpux::ir::types::Shape(ty.shape.0.clone()),
        ty.order,
        ty.elem_type,
        kind,
    )
}

// ---------------------------------------------------------------------------
// The output pattern (:1404-1501 + OutputConcatPattern)
// ---------------------------------------------------------------------------

struct OutputConcatPart {
    copy_op: OpId,
    slice_op: Option<OpId>,
    nce_op: OpId,
    #[allow(dead_code)]
    nce_input: usize,
}

struct OutputConcatPattern {
    concat: OpId,
    parts: Vec<OutputConcatPart>,
}

/// :1471-1501 `isSplitSupportedOnDPU` — a split along the major dim
/// (C for NCHW, H for NHWC) — the DPU IDU contiguous-block form.
fn is_split_supported_on_dpu(ctx: &IrContext, slice: OpId) -> bool {
    let in_shape = ctx
        .value_type(ctx.op(slice).operands[0])
        .shape
        .raw()
        .to_vec();
    let out_ty = ctx.value_type(ctx.op(slice).results[0]).clone();
    let out_shape = out_ty.shape.raw().to_vec();
    if in_shape.len() != out_shape.len() {
        return false;
    }
    let mut dims_difference = 0usize;
    let mut count = 0usize;
    for (i, (a, b)) in in_shape.iter().zip(out_shape.iter()).enumerate() {
        if a != b {
            dims_difference = i;
            count += 1;
        }
    }
    if count > 1 {
        return false;
    }
    // Dims4D::Act::C = 1, H = 2
    if dims_difference == 1 && out_ty.order == DimsOrder::NCHW {
        return true;
    }
    if dims_difference == 2 && out_ty.order == DimsOrder::NHWC {
        return true;
    }
    false
}

/// :1404-1470 `getOutputPattern`.
fn get_output_pattern(ctx: &IrContext, concat: OpId) -> Option<OutputConcatPattern> {
    let mut parts = Vec::new();
    for user in value_users(ctx, ctx.op(concat).results[0]) {
        let mut copy_out_ops: Vec<OpId> = Vec::new();
        let mut slice_op: Option<OpId> = None;
        if ctx.op(user).name == OpName::new("VPU", "Slice") {
            // case 1: Concat -> Slice -> Copy
            if !is_split_supported_on_dpu(ctx, user) {
                return None;
            }
            if !op_has_one_use(ctx, user) {
                return None;
            }
            for copy in value_users(ctx, ctx.op(user).results[0]) {
                if is_copy_op(ctx, Some(copy)) {
                    copy_out_ops.push(copy);
                } else {
                    return None;
                }
            }
            slice_op = Some(user);
        } else if is_copy_op(ctx, Some(user)) {
            // case 3: Concat -> Copy
            copy_out_ops.push(user);
        } else {
            return None;
        }
        for copy in copy_out_ops {
            for op_user in value_users(ctx, ctx.op(copy).results[0]) {
                if !is_nce_op(&ctx.op(op_user).name) {
                    return None;
                }
                // getIndexOfInput (:111-121)
                let index = ctx
                    .op(op_user)
                    .operands
                    .iter()
                    .position(|&o| ctx.defining_op(o) == Some(copy))
                    .expect("the NCE op reads the copy");
                parts.push(OutputConcatPart {
                    copy_op: copy,
                    slice_op,
                    nce_op: op_user,
                    nce_input: index,
                });
            }
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(OutputConcatPattern { concat, parts })
}

/// :1199-1214 `childOpsFitInCMX` — the consumers' operand+result sets
/// alongside the concat output (×2 under parallel consumers).
fn child_ops_fit_in_cmx(ctx: &IrContext, p: &OutputConcatPattern, cmx_size: i64) -> bool {
    let concat_size = ctx
        .value_type(ctx.op(p.concat).results[0])
        .total_alloc_size() as i64;
    let mut max_consumer_size: i64 = 0;
    for part in &p.parts {
        let mut consumer_input_size: i64 = 0;
        let slice_op = ctx
            .defining_op(ctx.op(part.copy_op).operands[0])
            .filter(|&o| ctx.op(o).name == OpName::new("VPU", "Slice"));
        for &input in &ctx.op(part.nce_op).operands {
            if ctx.defining_op(input) == Some(part.copy_op) && slice_op.is_none() {
                continue;
            }
            consumer_input_size += ctx.value_type(input).total_alloc_size() as i64;
        }
        let mut consumer_output_size: i64 = 0;
        for &r in &ctx.op(part.nce_op).results {
            consumer_output_size += ctx.value_type(r).total_alloc_size() as i64;
        }
        max_consumer_size = max_consumer_size.max(consumer_input_size + consumer_output_size);
    }
    if p.parts.len() > 1 {
        max_consumer_size *= 2;
    }
    max_consumer_size + concat_size <= cmx_size
}

/// :1216-1243 `areConcatPartsTypesConsistent` — no multi-cluster
/// parts at 1 tile, so the all-or-none check is trivially true (the
/// honest judgment; the distributed walk is the 1-tile unreachable).
fn output_pattern_can_be_cmxed(ctx: &IrContext, p: &OutputConcatPattern, cmx_size: i64) -> bool {
    if !child_ops_fit_in_cmx(ctx, p, cmx_size) {
        return false;
    }
    true
}

/// :1265-1294 `OutputConcatPattern::rewrite` — moveConcatToCMX +
/// replaceSliceCopy.
fn output_pattern_rewrite(ctx: &mut IrContext, p: &OutputConcatPattern) {
    // moveConcatToCMX (:1267-1290): the non-MC arm — retype the concat
    // result to CMX
    let concat_result = ctx.op(p.concat).results[0];
    let orig_ty = ctx.value_type(concat_result).clone();
    ctx.values[concat_result.0 as usize].ty = with_mem_kind(&orig_ty, MemoryKind::CMX_NN);
    // replaceSliceCopy (:1247-1262)
    for part in &p.parts {
        if let Some(orig_slice) = part.slice_op {
            // a NEW Slice on the (retyped) operand, same offsets/sizes
            let operand = ctx.op(orig_slice).operands[0];
            let offs = ctx.get_attr(orig_slice, "static_offsets").cloned();
            let sizes = ctx.get_attr(orig_slice, "static_sizes").cloned();
            let loc = ctx.op(orig_slice).loc.clone().unwrap_or_default();
            let new_ty = ctx.value_type(operand).clone();
            let new_slice = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPU", "Slice"),
                vec![operand],
                vec![new_ty],
                Some(loc),
                crate::vpux::ir::InsertPos::Before(orig_slice),
            );
            if let Some(a) = offs {
                ctx.set_attr(new_slice, "static_offsets", a);
            }
            if let Some(a) = sizes {
                ctx.set_attr(new_slice, "static_sizes", a);
            }
            let old = ctx.op(orig_slice).results[0];
            let new = ctx.op(new_slice).results[0];
            ctx.replace_all_uses_with(old, new);
            // the old Slice stays dead (the reference does not erase)
        }
        // the Copy bypass: copy result := copy input (the copy dies)
        let copy_result = ctx.op(part.copy_op).results[0];
        let copy_input = ctx.op(part.copy_op).operands[0];
        ctx.replace_all_uses_with(copy_result, copy_input);
    }
}

/// :427-528 `InputConcatPattern::rewrite` — the input side.
fn input_pattern_rewrite(ctx: &mut IrContext, p: &InputConcatPattern, input_only: bool) {
    // insertCopyAfterConcat (:375-392) — the input-only arm: the
    // concat result retyped CMX, ONE Copy back to the original space
    if input_only {
        let concat_result = ctx.op(p.concat).results[0];
        let orig_ty = ctx.value_type(concat_result).clone();
        ctx.values[concat_result.0 as usize].ty = with_mem_kind(&orig_ty, MemoryKind::CMX_NN);
        let loc = ctx.op(p.concat).loc.clone().unwrap_or_default();
        let copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPU", "Copy"),
            vec![concat_result],
            vec![orig_ty],
            Some(loc),
            crate::vpux::ir::InsertPos::After(p.concat),
        );
        let copied = ctx.op(copy).results[0];
        crate::vpux::dialect::ie::replace_all_uses_except(ctx, concat_result, copied, copy);
    }
    // the per-input rewrite (:430-527) — the non-MC arms only
    let first_nce_part = p.parts.iter().find(|part| part.nce_op.is_some());
    let operand_count = ctx.op(p.concat).operands.len();
    for idx in 0..operand_count {
        let part = &p.parts[idx];
        if part.copy_op.is_some() {
            // :499-506 — remove the input Copy (the concat reads the
            // NCE result directly; the Copy stays dead for the
            // canonicalizer, the reference's own behavior)
            let nce_result = ctx.op(part.copy_op.unwrap()).operands[0];
            ctx.set_operand(p.concat, idx, nce_result);
            continue;
        }
        // :510-527 — the const/block-arg inputs get a DDR→CMX Copy at
        // the FIRST NCE part's input memory space (non-MC arm)
        let Some(nce_part) = first_nce_part else {
            panic!("CMXConcat: no NCE part for the const-input mem space");
        };
        let mem_kind = ctx
            .value_type(ctx.op(nce_part.nce_op.unwrap()).operands[0])
            .mem_kind;
        let in_ty = ctx.value_type(part.value).clone();
        let new_ty = with_mem_kind(&in_ty, mem_kind);
        let loc = ctx.op(p.concat).loc.clone().unwrap_or_default();
        let copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPU", "Copy"),
            vec![part.value],
            vec![new_ty],
            Some(loc),
            crate::vpux::ir::InsertPos::Before(p.concat),
        );
        let new_input = ctx.op(copy).results[0];
        ctx.set_operand(p.concat, idx, new_input);
    }
}

/// :1619-1694 `CMXConcatPass::safeRunOnFunc` — the walk.
pub struct CMXConcatPass;

impl Pass for CMXConcatPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/cmx_concat.cpp:1295-1694"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            // :54-91 — the VFLoopAnalysis is built once per func (the
            // C++ getAnalysis; it is NOT updated as the pass rewrites)
            let vf_analysis = VfLoopAnalysis::new(ctx, body);
            let roots: Vec<OpId> = ctx
                .walk_block(body)
                .into_iter()
                .filter(|&o| {
                    ctx.op(o).block.is_some() && ctx.op(o).name == OpName::new("VPU", "Concat")
                })
                .collect();
            for concat in roots {
                if ctx.op(concat).block.is_none() {
                    continue; // erased by an earlier iteration
                }
                // :1631-1636
                if !is_potential_cmx_concat(ctx, concat) {
                    continue;
                }
                // :1638-1647 — the input/output shapes within the limit
                let out_shape = ctx
                    .value_type(ctx.op(concat).results[0])
                    .shape
                    .raw()
                    .to_vec();
                let over_limit = out_shape.iter().any(|&d| d > VPU_DIMENSION_LIMIT)
                    || ctx.op(concat).operands.iter().any(|&i| {
                        ctx.value_type(i)
                            .shape
                            .raw()
                            .iter()
                            .any(|&d| d > VPU_DIMENSION_LIMIT)
                    });
                if over_limit {
                    continue;
                }
                // :1649-1656
                let Some(mut input_pattern) = get_input_pattern(ctx, concat) else {
                    continue;
                };
                if !input_pattern_can_be_cmxed(
                    ctx,
                    &mut input_pattern,
                    TOTAL_CMX_SIZE,
                    &vf_analysis,
                )
                .map_err(|e| PassError {
                    pass: PASS,
                    message: e,
                })? {
                    continue;
                }
                // :1658-1685 — the output pattern + compatibility
                let output_pattern = get_output_pattern(ctx, concat);
                let mut input_only = false;
                match &output_pattern {
                    Some(out_p) => {
                        if !output_pattern_can_be_cmxed(ctx, out_p, TOTAL_CMX_SIZE) {
                            continue;
                        }
                        // areInputOutputPatternsCompatible (:1521-1613):
                        // no multi-cluster parts at 1 tile — the
                        // distributed walks are unreachable, both sides
                        // non-distributed → compatible
                        output_pattern_rewrite(ctx, out_p);
                    }
                    None => {
                        if input_concat_only_meet_requirement(ctx, &input_pattern, TOTAL_CMX_SIZE) {
                            input_only = true;
                        } else {
                            continue;
                        }
                    }
                }
                // :1687 — inputPattern.rewrite()
                input_pattern_rewrite(ctx, &input_pattern, input_only);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn ty(shape: Vec<i64>, kind: MemoryKind) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            kind,
        )
    }

    fn nconv(b: &mut OpBuilder, body: crate::vpux::ir::BlockId, src: ValueId, ch: i64) -> OpId {
        b.create(
            OpName::new("VPU", "NCE.Convolution"),
            vec![src],
            vec![ty(vec![1, ch, 1, 1], MemoryKind::CMX_NN)],
            body,
        )
    }

    /// THE INPUT-ONLY FIRING FORM (the LLM graph's 84-concat class):
    /// two tiled convs (CMX results) -> Copy(CMX->DDR) each -> Concat
    /// (N-axis) -> PermuteCast user. The concat is retyped CMX, ONE
    /// Copy(CMX->DDR) inserted after it, both input copies left dead.
    #[test]
    fn input_only_arm_fires() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, concat, pc, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            let src = b.create(
                OpName::new("VPU", "fake_src"),
                vec![],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::CMX_NN)],
                body,
            );
            let src_v = b.ctx().op(src).results[0];
            let nce0 = nconv(&mut b, body, src_v, 2048);
            let nce1 = nconv(&mut b, body, src_v, 2048);
            let mut inputs = vec![];
            for nce in [nce0, nce1] {
                let nce_v = b.ctx().op(nce).results[0];
                let cpy = b.create(
                    OpName::new("VPU", "Copy"),
                    vec![nce_v],
                    vec![ty(vec![1, 2048, 1, 1], MemoryKind::DDR)],
                    body,
                );
                inputs.push(b.ctx().op(cpy).results[0]);
            }
            let concat = b.create(
                OpName::new("VPU", "Concat"),
                inputs,
                vec![ty(vec![2, 2048, 1, 1], MemoryKind::DDR)],
                body,
            );
            b.ctx().set_attr(
                concat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 1, 0, 0, 0]),
            );
            let concat_v = b.ctx().op(concat).results[0];
            let pc = b.create(
                OpName::new("VPU", "PermuteCast"),
                vec![concat_v],
                vec![ty(vec![2, 2048, 1, 1], MemoryKind::DDR)],
                body,
            );
            let pc_v = b.ctx().op(pc).results[0];
            b.ctx().op_mut(ret).operands = vec![pc_v];
            b.ctx().values[pc_v.0 as usize]
                .uses
                .push(crate::vpux::ir::Use {
                    op: ret,
                    operand: 0,
                });
            (body, concat, pc, ret)
        };
        let _ = ret;

        let mut pass = CMXConcatPass;
        let pctx = PassContext::default();
        pass.run(&mut ctx, &pctx).expect("the pass runs");

        // the concat is CMX-typed
        let concat_result = ctx.op(concat).results[0];
        assert_eq!(
            ctx.value_type(concat_result).mem_kind,
            MemoryKind::CMX_NN,
            "the concat result is retyped CMX"
        );
        let copies = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).block.is_some() && ctx.op(o).name == OpName::new("VPU", "Copy"))
            .count();
        // 2 dead input copies + 1 inserted output copy = 3
        assert_eq!(copies, 3, "the input copies stay (dead), one inserted");
        // the PermuteCast reads the inserted Copy (DDR)
        let pc_operand = ctx.op(pc).operands[0];
        assert_eq!(
            ctx.value_type(pc_operand).mem_kind,
            MemoryKind::DDR,
            "the viewlike chain stays in DDR through the inserted copy"
        );
    }

    /// THE FULL OUTPUT-PATTERN FIRING FORM: Concat -> Copy(DDR->CMX) ->
    /// NCE. The concat is retyped CMX, the output copy bypassed (dead).
    #[test]
    fn output_pattern_arm_fires() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, concat, consumer) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            let src = b.create(
                OpName::new("VPU", "fake_src"),
                vec![],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::CMX_NN)],
                body,
            );
            let src_v = b.ctx().op(src).results[0];
            let nce0 = nconv(&mut b, body, src_v, 2048);
            let nce1 = nconv(&mut b, body, src_v, 2048);
            let mut inputs = vec![];
            for nce in [nce0, nce1] {
                let nce_v = b.ctx().op(nce).results[0];
                let cpy = b.create(
                    OpName::new("VPU", "Copy"),
                    vec![nce_v],
                    vec![ty(vec![1, 2048, 1, 1], MemoryKind::DDR)],
                    body,
                );
                inputs.push(b.ctx().op(cpy).results[0]);
            }
            let concat = b.create(
                OpName::new("VPU", "Concat"),
                inputs,
                vec![ty(vec![2, 2048, 1, 1], MemoryKind::DDR)],
                body,
            );
            b.ctx().set_attr(
                concat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 1, 0, 0, 0]),
            );
            let concat_v = b.ctx().op(concat).results[0];
            let out_copy = b.create(
                OpName::new("VPU", "Copy"),
                vec![concat_v],
                vec![ty(vec![2, 2048, 1, 1], MemoryKind::CMX_NN)],
                body,
            );
            let oc_v = b.ctx().op(out_copy).results[0];
            let consumer = b.create(
                OpName::new("VPU", "NCE.Convolution"),
                vec![oc_v],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::CMX_NN)],
                body,
            );
            let c_v = b.ctx().op(consumer).results[0];
            b.ctx().op_mut(ret).operands = vec![c_v];
            b.ctx().values[c_v.0 as usize]
                .uses
                .push(crate::vpux::ir::Use {
                    op: ret,
                    operand: 0,
                });
            (body, concat, consumer)
        };
        let _ = body;

        let mut pass = CMXConcatPass;
        let pctx = PassContext::default();
        pass.run(&mut ctx, &pctx).expect("the pass runs");

        let concat_result = ctx.op(concat).results[0];
        assert_eq!(ctx.value_type(concat_result).mem_kind, MemoryKind::CMX_NN);
        // the consumer reads the concat result directly (the copy bypassed)
        assert_eq!(ctx.op(consumer).operands[0], concat_result);
    }

    /// THE VF FIRING FORM (the LFM prefill's windowed pool band): the
    /// windowed NCE.AveragePool clones carry the VF-loop attrs; the
    /// Concat reads them through Copy(CMX->DDR) parts. The VF fit
    /// check passes (the windowed footprint is far under CMX), the
    /// regular checks pass, and the input-only arm fires.
    #[test]
    fn vf_fit_arm_passes_then_input_only_fires() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, concat, pc) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            let src = b.create(
                OpName::new("VPU", "fake_src"),
                vec![],
                vec![ty(vec![1, 16, 16, 8], MemoryKind::CMX_NN)],
                body,
            );
            let src_v = b.ctx().op(src).results[0];
            let mut inputs = vec![];
            for tile in [0i64, 1i64] {
                let pool = b.create(
                    OpName::new("VPU", "NCE.AveragePool"),
                    vec![src_v],
                    vec![ty(vec![1, 16, 16, 8], MemoryKind::CMX_NN)],
                    body,
                );
                b.ctx().set_attr(
                    pool,
                    "vf_loop_index",
                    Attribute::Int {
                        value: 5,
                        width: 64,
                    },
                );
                b.ctx().set_attr(
                    pool,
                    "vf_loop_tile_index",
                    Attribute::Int {
                        value: tile,
                        width: 64,
                    },
                );
                let pool_v = b.ctx().op(pool).results[0];
                let cpy = b.create(
                    OpName::new("VPU", "Copy"),
                    vec![pool_v],
                    vec![ty(vec![1, 16, 16, 8], MemoryKind::DDR)],
                    body,
                );
                inputs.push(b.ctx().op(cpy).results[0]);
            }
            let concat = b.create(
                OpName::new("VPU", "Concat"),
                inputs,
                vec![ty(vec![2, 16, 16, 8], MemoryKind::DDR)],
                body,
            );
            b.ctx().set_attr(
                concat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 1, 0, 0, 0]),
            );
            let concat_v = b.ctx().op(concat).results[0];
            let pc = b.create(
                OpName::new("VPU", "PermuteCast"),
                vec![concat_v],
                vec![ty(vec![2, 16, 16, 8], MemoryKind::DDR)],
                body,
            );
            let pc_v = b.ctx().op(pc).results[0];
            b.ctx().op_mut(ret).operands = vec![pc_v];
            b.ctx().values[pc_v.0 as usize]
                .uses
                .push(crate::vpux::ir::Use {
                    op: ret,
                    operand: 0,
                });
            (body, concat, pc)
        };

        let mut pass = CMXConcatPass;
        let pctx = PassContext::default();
        pass.run(&mut ctx, &pctx).expect("the pass runs");

        // the fit check passed and the input-only arm fired: the
        // concat is CMX-typed, ONE Copy(CMX->DDR) inserted after it,
        // the PermuteCast reads the inserted copy
        let concat_result = ctx.op(concat).results[0];
        assert_eq!(
            ctx.value_type(concat_result).mem_kind,
            MemoryKind::CMX_NN,
            "the VF-windowed concat is retyped CMX (the fit check passed)"
        );
        let pc_operand = ctx.op(pc).operands[0];
        assert_eq!(
            ctx.value_type(pc_operand).mem_kind,
            MemoryKind::DDR,
            "the viewlike user reads the inserted DDR copy"
        );
        let copies = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).block.is_some() && ctx.op(o).name == OpName::new("VPU", "Copy"))
            .count();
        // 2 dead input copies + 1 inserted output copy = 3
        assert_eq!(copies, 3, "the input copies stay (dead), one inserted");
    }

    /// The VF fit check DECLINES when a tile of the same loop carries
    /// an SW op whose footprint pushes the peak over CMX — the concat
    /// stays DDR even though concatFitsInCMX alone would pass (the
    /// regular checks never run).
    #[test]
    fn vf_fit_declines_oversized_tile_op() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, concat) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            let src = b.create(
                OpName::new("VPU", "fake_src"),
                vec![],
                vec![ty(vec![1, 16, 16, 8], MemoryKind::CMX_NN)],
                body,
            );
            let src_v = b.ctx().op(src).results[0];
            let mut inputs = vec![];
            for tile in [0i64, 1i64] {
                let pool = b.create(
                    OpName::new("VPU", "NCE.AveragePool"),
                    vec![src_v],
                    vec![ty(vec![1, 16, 16, 8], MemoryKind::CMX_NN)],
                    body,
                );
                b.ctx().set_attr(
                    pool,
                    "vf_loop_index",
                    Attribute::Int {
                        value: 5,
                        width: 64,
                    },
                );
                b.ctx().set_attr(
                    pool,
                    "vf_loop_tile_index",
                    Attribute::Int {
                        value: tile,
                        width: 64,
                    },
                );
                let pool_v = b.ctx().op(pool).results[0];
                let cpy = b.create(
                    OpName::new("VPU", "Copy"),
                    vec![pool_v],
                    vec![ty(vec![1, 16, 16, 8], MemoryKind::DDR)],
                    body,
                );
                inputs.push(b.ctx().op(cpy).results[0]);
            }
            // a tile-2 SoftMax in the SAME loop, not feeding the
            // concat: its operand+result footprint (2 x 33 MB) is the
            // per-tile SW maximum, far over the 1,471,472-B CMX
            let big = b.create(
                OpName::new("VPU", "fake_big"),
                vec![],
                vec![ty(vec![1, 64, 512, 512], MemoryKind::DDR)],
                body,
            );
            let big_v = b.ctx().op(big).results[0];
            let softmax = b.create(
                OpName::new("VPU", "SoftMax"),
                vec![big_v],
                vec![ty(vec![1, 64, 512, 512], MemoryKind::DDR)],
                body,
            );
            b.ctx().set_attr(
                softmax,
                "vf_loop_index",
                Attribute::Int {
                    value: 5,
                    width: 64,
                },
            );
            b.ctx().set_attr(
                softmax,
                "vf_loop_tile_index",
                Attribute::Int {
                    value: 2,
                    width: 64,
                },
            );
            let concat = b.create(
                OpName::new("VPU", "Concat"),
                inputs,
                vec![ty(vec![2, 16, 16, 8], MemoryKind::DDR)],
                body,
            );
            b.ctx().set_attr(
                concat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 1, 0, 0, 0]),
            );
            let concat_v = b.ctx().op(concat).results[0];
            let pc = b.create(
                OpName::new("VPU", "PermuteCast"),
                vec![concat_v],
                vec![ty(vec![2, 16, 16, 8], MemoryKind::DDR)],
                body,
            );
            let pc_v = b.ctx().op(pc).results[0];
            b.ctx().op_mut(ret).operands = vec![pc_v];
            b.ctx().values[pc_v.0 as usize]
                .uses
                .push(crate::vpux::ir::Use {
                    op: ret,
                    operand: 0,
                });
            (body, concat)
        };

        let mut pass = CMXConcatPass;
        let pctx = PassContext::default();
        pass.run(&mut ctx, &pctx).expect("the pass runs");

        let concat_result = ctx.op(concat).results[0];
        assert_eq!(
            ctx.value_type(concat_result).mem_kind,
            MemoryKind::DDR,
            "the VF fit check declines: the concat stays DDR"
        );
        let copies = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).block.is_some() && ctx.op(o).name == OpName::new("VPU", "Copy"))
            .count();
        // only the 2 live input copies — no output copy inserted
        assert_eq!(copies, 2, "no Copy is inserted on the decline");
    }

    /// `areAnyInputsInPlace` — an `is_inplace` NCEEltwise producer
    /// declines the concat (the attr spelling's own pin:
    /// vertical_fusion_utils.hpp:16).
    #[test]
    fn in_place_eltwise_input_declines() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, concat) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            let src = b.create(
                OpName::new("VPU", "fake_src"),
                vec![],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::CMX_NN)],
                body,
            );
            let src_v = b.ctx().op(src).results[0];
            let elt = b.create(
                OpName::new("VPU", "NCE.Eltwise"),
                vec![src_v, src_v],
                vec![ty(vec![1, 2048, 1, 1], MemoryKind::CMX_NN)],
                body,
            );
            b.ctx().set_attr(elt, "is_inplace", Attribute::Bool(true));
            let elt_v = b.ctx().op(elt).results[0];
            let cpy = b.create(
                OpName::new("VPU", "Copy"),
                vec![elt_v],
                vec![ty(vec![1, 2048, 1, 1], MemoryKind::DDR)],
                body,
            );
            let cpy_v = b.ctx().op(cpy).results[0];
            let concat = b.create(
                OpName::new("VPU", "Concat"),
                vec![cpy_v],
                vec![ty(vec![1, 2048, 1, 1], MemoryKind::DDR)],
                body,
            );
            let concat_v = b.ctx().op(concat).results[0];
            let pc = b.create(
                OpName::new("VPU", "PermuteCast"),
                vec![concat_v],
                vec![ty(vec![1, 2048, 1, 1], MemoryKind::DDR)],
                body,
            );
            let pc_v = b.ctx().op(pc).results[0];
            b.ctx().op_mut(ret).operands = vec![pc_v];
            b.ctx().values[pc_v.0 as usize]
                .uses
                .push(crate::vpux::ir::Use {
                    op: ret,
                    operand: 0,
                });
            (body, concat)
        };
        let _ = body;

        let mut pass = CMXConcatPass;
        let pctx = PassContext::default();
        pass.run(&mut ctx, &pctx).expect("the pass runs");

        let concat_result = ctx.op(concat).results[0];
        assert_eq!(
            ctx.value_type(concat_result).mem_kind,
            MemoryKind::DDR,
            "the in-place Eltwise input declines the CMX move"
        );
    }
}
