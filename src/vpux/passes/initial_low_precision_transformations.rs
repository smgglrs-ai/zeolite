//! IE.arch37xx.initial-low-precision-transformations — the rewriter
//! executor (initial_low_precision_transformations_pipeline_rewriter_
//! executor.cpp:27-77) whose NPU40XX-inherited strategy
//! (NPU37XX/dialect/IE/impl/initial_low_precision_transformations_
//! pipeline_strategy.cpp:12-18 — NPU40XX's strategies_initializer
//! reuses the arch37xx strategy verbatim) registers THREE rewriter
//! sets at benefit levels [2,1,0] (`getBenefitLevels(3)`,
//! utils/passes.cpp:22-28):
//!
//! 1. decompose-multi-zp-quantization (benefit 2) — the GATES are
//!    translated below (the config defaults + the pattern-ops
//!    structure); the rewrite bodies are recorded gaps that error
//!    LOUDLY if a graph would ever pass them (the no-stand-in rule).
//!    On the pinned LLM graph every root declines (see
//!    [`decompose_multi_zp_would_fire`]).
//! 2. **weights-dequantize-to-dynamic-dequantize (benefit 1) — THE
//!    ROOT OWNER, TRANSLATED 1:1**
//!    (weights_dequantize_to_dynamic_dequantize.cpp:20-270): builds
//!    the `IE.DynamicDequantize`{vpux.weights_import_dyn_dequant}
//!    form from the canonical's Convert+Subtract+Multiply chains via
//!    the shared [`WeightsDequantizeStructureInfo`] matcher
//!    (IE/utils/fake_quantize_utils.cpp:132-788, translated here in
//!    full). This is the pass that unblocks the whole A→G
//!    decompression chain: without it the graph keeps the
//!    multiply-heavy dequant chains (the exit census's Multiply +253 /
//!    most of const.Declare −2543 deltas).
//! 3. consolidate-weights-dequantization (benefit 0) — gates
//!    translated, rewrites recorded (same discipline as set 1; see
//!    [`consolidate_would_fire`]).
//!
//! THE MEMBER-13 EVIDENCE (the reference's own BEFORE/AFTER dumps,
//! `~/.cache/zeolite/refdump/ds-ie/probe-ilp{,-after}.ir`): 508 → 310
//! IE.Multiply, −2 IE.Subtract, +198 IE.DynamicDequantize — every
//! DynDeq carrying `vpux.weights_import_dyn_dequant` (set 2's own
//! marker; sets 1/3 leave none of their artifacts), const.Declare
//! 774 → 774 (the raw re-cast declare replaces the folded one).
//!
//! SUBSTRATE NOTE (the storage model): the reference's const.Declare
//! carries the full symbolic transformation chain
//! (`tensor<1536x12x128xf16> : tensor<1536x12x128xsi4>,
//! [#const.ConvertElemType<si8>, #const.CastElemType<f16>]`) — the IE
//! importer fuses the kept data Converts into the content attr. THIS
//! substrate fuses them at the PostImport canonicalizer instead (the
//! member-8 `convert` fold — census-identical at the member-11
//! boundary, verified by the walk); the fold now stamps `storage_elem`
//! with the base content element (the same `CastElemTypeAttr::
//! transform == Content::moveBuffer` semantics
//! const/utils/cast_elem_type.cpp:34-38 that `create_or_fold_convert`
//! records), which is what `getTrueElemType` reads.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{ElemType, NdType};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");
const CONVERT: fn() -> OpName = || OpName::new("IE", "Convert");
const MULTIPLY: fn() -> OpName = || OpName::new("IE", "Multiply");
const SUBTRACT: fn() -> OpName = || OpName::new("IE", "Subtract");
const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
const AFFINE_RESHAPENAME: fn() -> OpName = || OpName::new("IE", "AffineReshape");
const RESHAPE: fn() -> OpName = || OpName::new("IE", "Reshape");
const DYNAMIC_DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "DynamicDequantize");
const MATMUL: fn() -> OpName = || OpName::new("IE", "MatMul");
const FULLY_CONNECTED: fn() -> OpName = || OpName::new("IE", "FullyConnected");
const CONVOLUTION: fn() -> OpName = || OpName::new("IE", "Convolution");
const GROUP_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "GroupConvolution");
const GATHER: fn() -> OpName = || OpName::new("IE", "Gather");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");
const FUNC_RETURN: fn() -> OpName = || OpName::new("func", "return");

/// token_length_regime_utils.hpp:17 `DECODE_MAX_TOKEN_LENGTH` (the
/// data-bound regime bound `isDataBoundPattern` shares with
/// unroll-fully-connected).
const DECODE_MAX_TOKEN_LENGTH: i64 = 16;

/// The rewriters of the executor's sets 1 and 3 whose REWRITE BODIES
/// are not translated this round — the match gates are (below), so a
/// graph that would fire them trips the executor loudly instead of
/// silently missing the rewrite (the no-stand-in rule).
pub const ILP_GAPS: &[&str] = &[
    "decomposePerChannelPattern (decompose_multi_zp_quantization_pattern.cpp:56-101) — the ReduceSum/zp-correction rewrite",
    "GroupWisePatternRewriter::matchAndRewrite body (decompose_multi_zp_quantization_pattern.cpp:334-433) — the group-wise zp decomposition",
    "WeightsDequantizeRewriter::staticMatchAndRewrite (consolidate_weights_dequantization.cpp:105-256) — the artificial_dequant build",
    "WeightsDequantizeRewriter::dynamicMatchAndRewrite (consolidate_weights_dequantization.cpp:258-347) — the dynamic-scale DynDeq build",
];

// ---------------------------------------------------------------------------
// getTrueElemType / getTrueInputValue (fake_quantize_utils.cpp:472-502)
// ---------------------------------------------------------------------------

/// fake_quantize_utils.cpp:491-502 `IE::getTrueElemType`: the element
/// type the weights/zp had at IMPORT — for a const.Declare, the BASE
/// content element (the pre-cast storage this substrate records as
/// `storage_elem`; the reference reads
/// `getContentAttr().getBaseContent().getElementType()`); for an
/// IE.Convert, the convert input's element (the "historically, assume
/// that convert op's input is weights" note at :495-498).
pub fn get_true_elem_type(ctx: &IrContext, op: OpId) -> Option<ElemType> {
    let od = ctx.op(op);
    if od.name == DECLARE() {
        // the base content element; when no cast was folded the base
        // IS the result element
        ie::storage_elem_of(ctx, op).or_else(|| Some(ctx.value(od.results[0]).ty.elem_type))
    } else if od.name == CONVERT() {
        Some(ctx.value(od.operands[0]).ty.elem_type)
    } else {
        None
    }
}

/// fake_quantize_utils.cpp:472-489 `IE::getTrueInputValue`: the value
/// the weights had at import — for a const.Declare, a NEW declare
/// re-typed at the true (base) element (`transform().castElemType`,
/// the appended moveBuffer cast); for an IE.Convert, its input.
pub fn get_true_input_value(rw: &mut PatternRewriter, op: OpId) -> Option<ValueId> {
    let od = rw.ctx.op(op);
    if od.name == DECLARE() {
        let elem = get_true_elem_type(rw.ctx, op)?;
        let ty = rw.ctx.value(od.results[0]).ty.clone();
        if ty.elem_type == elem {
            return Some(od.results[0]);
        }
        let new_ty = NdType::new(ty.shape.clone(), ty.order, elem, ty.mem_kind);
        let loc = format!("{}.base_shift", od.loc.clone().unwrap_or_default());
        let new = crate::vpux::ir::create_op_at(
            rw.ctx,
            DECLARE(),
            vec![],
            vec![new_ty],
            Some(loc),
            InsertPos::Before(op),
        );
        clone_const_payload(rw.ctx, new, op);
        Some(rw.ctx.op(new).results[0])
    } else if od.name == CONVERT() {
        Some(rw.ctx.op(op).operands[0])
    } else {
        None
    }
}

/// Copy a const.Declare's content payload window onto a new declare
/// (the ContentAttr base rides unchanged through CastElemType —
/// moveBuffer keeps the bytes).
fn clone_const_payload(ctx: &mut IrContext, new: OpId, base: OpId) {
    for key in ["content", "content_bytes"] {
        if let Some(a) = ctx.get_attr(base, key).cloned() {
            ctx.set_attr(new, key, a);
        }
    }
    if let Some(a) = ctx.get_attr(base, "content_attr").cloned() {
        ctx.set_attr(new, "content_attr", a);
    }
}

// ---------------------------------------------------------------------------
// WeightsDequantizeStructureInfo (fake_quantize_utils.cpp:132-788)
// ---------------------------------------------------------------------------

/// The WD-chain matcher state (fake_quantize_utils.hpp:49-198 — the
/// header's own ASCII diagrams are the contract):
///
/// ```text
///   Const::Declare (i4/u8/... base, CastElemType<f16>)   or  BlockArg
///          |  (optionally through the Convert the importer folds)
///          |      Shift Const
///          |           |
///       Optional Subtract
///          |      Scale Const
///          |           |
///       Optional Multiply   <- getLastOp() when both are present
/// ```
///
/// Subtract and Multiply are optional individually (they can be folded
/// away — a per-channel scale of exactly 1.0 folds before this pass),
/// but the chain must contain at least the root.
#[derive(Clone)]
pub struct WeightsDequantizeStructureInfo {
    shift: Option<ValueId>,
    scale: Option<ValueId>,
    input_value: ValueId,
    low_precision_type: Option<ElemType>,
    op_chain: Vec<OpId>,
}

fn value_users(ctx: &IrContext, v: ValueId) -> Vec<OpId> {
    ctx.users(v)
}

fn single_user(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let u = value_users(ctx, v);
    if u.len() == 1 {
        Some(u[0])
    } else {
        None
    }
}

fn result_of(ctx: &IrContext, op: OpId) -> ValueId {
    ctx.op(op).results[0]
}

fn is_block_arg(ctx: &IrContext, v: ValueId) -> bool {
    ctx.defining_op(v).is_none()
}

/// fake_quantize_utils.cpp:138-184 `isOnWeightsAsInputPath` (anonymous
/// namespace): the op leads to the WEIGHTS (operand-1) input of a
/// weighted op through ≤8 ViewLike/Transpose ops; Gather continues the
/// walk on its input path; func::Return allows isolated functional
/// tests. A 16-bit integer low-precision type short-circuits true
/// (a U16→FP16 Convert would otherwise propagate out of range).
fn is_on_weights_as_input_path(
    ctx: &IrContext,
    mut op: OpId,
    low_precision_type: Option<ElemType>,
) -> bool {
    const MAX_CHAIN_LENGTH: usize = 8;
    if let Some(t) = low_precision_type {
        if t.is_integer() && t.bit_width() == 16 {
            return true;
        }
    }
    for _ in 0..MAX_CHAIN_LENGTH {
        let Some(user) = single_user(ctx, result_of(ctx, op)) else {
            return false;
        };
        let un = ctx.op(user).name.clone();
        if un == CONVOLUTION()
            || un == GROUP_CONVOLUTION()
            || un == MATMUL()
            || un == FULLY_CONNECTED()
        {
            // must be the weights (operand 1) input
            return ctx.op(user).operands[1] == result_of(ctx, op);
        }
        if un == GATHER() {
            if ctx.op(user).operands[0] != result_of(ctx, op) {
                return false;
            }
            op = user;
            continue;
        }
        if un == FUNC_RETURN() {
            // Allows functional tests to validate isolated
            // DynamicDequantize layers.
            return true;
        }
        if un != RESHAPE() && un != AFFINE_RESHAPENAME() && un != TRANSPOSE() && un != CONVERT() {
            return false;
        }
        op = user;
    }
    // VPUX_THROW in the reference ("op-chain exceeded the pattern match
    // limit") — the substrate declines instead of aborting the pass;
    // the walk census would surface the missing rewrite.
    false
}

/// fake_quantize_utils.cpp:188-207 `isOnWeightsPath`.
#[allow(dead_code)]
fn is_on_weights_path(ctx: &IrContext, op: OpId, low_precision_type: Option<ElemType>) -> bool {
    const MAX_CHAIN_LENGTH: usize = 8;
    let mut current = op;
    for _ in 0..MAX_CHAIN_LENGTH {
        let Some(user) = single_user(ctx, result_of(ctx, current)) else {
            return false;
        };
        let un = ctx.op(user).name.clone();
        if un == FUNC_RETURN() {
            return false;
        }
        if un == CONVOLUTION()
            || un == GROUP_CONVOLUTION()
            || un == MATMUL()
            || un == FULLY_CONNECTED()
        {
            break;
        }
        current = user;
    }
    is_on_weights_as_input_path(ctx, op, low_precision_type)
}

impl WeightsDequantizeStructureInfo {
    /// :422-431 `create(Const::DeclareOp)`.
    pub fn create_from_declare(ctx: &IrContext, orig: OpId, op_user: Option<OpId>) -> Option<Self> {
        let mut info = WeightsDequantizeStructureInfo {
            shift: None,
            scale: None,
            input_value: ValueId(0),
            low_precision_type: None,
            op_chain: Vec::new(),
        };
        info.initialize_structure_declare(ctx, orig, op_user)
            .then_some(info)
    }

    /// :433-442 `create(IE::ConvertOp)`.
    pub fn create_from_convert(ctx: &IrContext, orig: OpId, op_user: Option<OpId>) -> Option<Self> {
        let mut info = WeightsDequantizeStructureInfo {
            shift: None,
            scale: None,
            input_value: ValueId(0),
            low_precision_type: None,
            op_chain: Vec::new(),
        };
        info.initialize_structure_convert(ctx, orig, op_user)
            .then_some(info)
    }

    /// :209-281 `checkAndSet` — is this Subtract/Multiply input a valid
    /// shift/scale? Block args, consts (when allowed), and the
    /// block-arg-backed Convert/StridedSlice/Gather/AffineReshape forms
    /// qualify.
    fn check_and_set(
        &self,
        ctx: &IrContext,
        value: ValueId,
        allow_constant: bool,
        is_scale_path: bool,
    ) -> Option<ValueId> {
        let prev_op = *self.op_chain.last()?;

        if is_block_arg(ctx, value) {
            return Some(value);
        }
        let defining = ctx.defining_op(value)?;
        if defining == prev_op {
            return None;
        }
        let dn = ctx.op(defining).name.clone();
        if dn == DECLARE() {
            if !allow_constant {
                return None;
            }
            return Some(value);
        }
        if dn == CONVERT() {
            let convert_input = ctx.op(defining).operands[0];
            if is_block_arg(ctx, convert_input) {
                return Some(convert_input);
            }
            if is_scale_path {
                if let Some(producer) = ctx.defining_op(convert_input) {
                    if ctx.op(producer).name == AFFINE_RESHAPENAME()
                        && is_block_arg(ctx, ctx.op(producer).operands[0])
                    {
                        return Some(result_of(ctx, defining));
                    }
                }
            }
        }
        if dn == crate::vpux::ir::OpName::new("IE", "StridedSlice") {
            let in0 = ctx.op(defining).operands[0];
            if is_block_arg(ctx, in0) {
                return Some(result_of(ctx, defining));
            }
        }
        if dn == GATHER() {
            let gather_input = ctx.op(defining).operands[0];
            if is_block_arg(ctx, gather_input) {
                return Some(result_of(ctx, defining));
            }
            if is_scale_path {
                if let Some(inp) = ctx.defining_op(gather_input) {
                    let indices_const = ctx
                        .defining_op(ctx.op(defining).operands[1])
                        .map(|d| ctx.op(d).name == DECLARE())
                        .unwrap_or(false);
                    if ctx.op(inp).name == DECLARE() && !indices_const {
                        return Some(result_of(ctx, defining));
                    }
                }
            }
        }
        if dn == AFFINE_RESHAPENAME() {
            let in0 = ctx.op(defining).operands[0];
            if is_block_arg(ctx, in0) {
                return Some(result_of(ctx, defining));
            }
        }
        None
    }

    /// :283-298 `initializeStructure(IE::MultiplyOp)`.
    fn initialize_structure_multiply(&mut self, ctx: &IrContext, multiply: OpId) -> bool {
        let (in1, in2) = (ctx.op(multiply).operands[0], ctx.op(multiply).operands[1]);
        // Retrieve scale (input2 with constants allowed, then input1
        // without).
        self.scale = self
            .check_and_set(ctx, in2, true, true)
            .or_else(|| self.check_and_set(ctx, in1, false, true));
        if self.scale.is_none() {
            return false;
        }
        // To avoid unwanted matching on WAI cases, check the weights
        // path when the weights are not const.
        if !self.has_const_weights(ctx)
            && !is_on_weights_as_input_path(ctx, multiply, self.low_precision_type)
        {
            return false;
        }
        self.op_chain.push(multiply);
        true
    }

    /// :300-322 `initializeStructure(IE::SubtractOp)`.
    fn initialize_structure_subtract(&mut self, ctx: &IrContext, subtract: OpId) -> bool {
        // Default shift to the second operand of Subtract to avoid
        // confusion with weights.
        self.shift = self.check_and_set(ctx, ctx.op(subtract).operands[1], true, false);
        if self.shift.is_none() {
            return false;
        }
        let Some(op_user) = single_user(ctx, result_of(ctx, subtract)) else {
            return false;
        };
        self.op_chain.push(subtract);
        if ctx.op(op_user).name == MULTIPLY() {
            return self.initialize_structure_multiply(ctx, op_user);
        }
        self.has_const_weights(ctx)
            || is_on_weights_as_input_path(ctx, subtract, self.low_precision_type)
    }

    /// :324-365 `initializeStructure(IE::ConvertOp)`.
    fn initialize_structure_convert(
        &mut self,
        ctx: &IrContext,
        convert: OpId,
        op_user: Option<OpId>,
    ) -> bool {
        self.op_chain.push(convert);
        let mut op_user = match op_user {
            Some(u) => Some(u),
            None => single_user(ctx, result_of(ctx, convert)),
        };
        self.input_value = result_of(ctx, convert);
        if is_block_arg(ctx, ctx.op(convert).operands[0]) {
            self.low_precision_type = get_true_elem_type(ctx, convert);
            // There could be a Transpose after the Convert:
            // WAI -> Convert -> Transpose -> Subtract/Multiply -> ...
            if let Some(user) = op_user {
                if ctx.op(user).name == TRANSPOSE() {
                    self.input_value = result_of(ctx, user);
                    self.op_chain.push(user);
                    op_user = single_user(ctx, result_of(ctx, user));
                }
            }
        }
        let user = match op_user {
            Some(u) => u,
            None => return false,
        };
        // Prevent rematching already processed ConvertOps.
        if ctx.op(user).name == FAKE_QUANTIZE() || ctx.op(user).name == DYNAMIC_DEQUANTIZE() {
            return false;
        }
        if ctx.op(user).name == SUBTRACT() {
            return self.initialize_structure_subtract(ctx, user);
        }
        if ctx.op(user).name == MULTIPLY() {
            return self.initialize_structure_multiply(ctx, user);
        }
        false
    }

    /// :367-417 `initializeStructure(Const::DeclareOp)`.
    fn initialize_structure_declare(
        &mut self,
        ctx: &IrContext,
        declare: OpId,
        op_user: Option<OpId>,
    ) -> bool {
        self.op_chain.push(declare);
        self.input_value = result_of(ctx, declare);
        self.low_precision_type = get_true_elem_type(ctx, declare);

        // The (already-folded) content type must be floating point —
        // in case of an explicit Convert, expect it fused first.
        let casted_elem = ctx.value(result_of(ctx, declare)).ty.elem_type;
        if !casted_elem.is_float() {
            return false;
        }
        // WD structure must contain at least one CastElemType
        // transformation (low-precision -> high-precision).
        let true_elem = match self.low_precision_type {
            Some(t) => t,
            None => return false,
        };
        if true_elem == casted_elem {
            return false;
        }

        // When a specific user is provided use it directly; otherwise
        // the first user that hasn't already been quantized.
        let next_op = match op_user {
            Some(u) => Some(u),
            None => value_users(ctx, result_of(ctx, declare))
                .into_iter()
                .find(|&u| {
                    let n = ctx.op(u).name.clone();
                    n != FAKE_QUANTIZE() && n != DYNAMIC_DEQUANTIZE()
                }),
        };
        let next = match next_op {
            Some(n) => n,
            None => return false,
        };
        if ctx.op(next).name == FAKE_QUANTIZE() || ctx.op(next).name == DYNAMIC_DEQUANTIZE() {
            return false;
        }
        if ctx.op(next).name == SUBTRACT() {
            return self.initialize_structure_subtract(ctx, next);
        }
        if ctx.op(next).name == MULTIPLY() {
            return self.initialize_structure_multiply(ctx, next);
        }
        true
    }

    /// :444-447 `getLastOp`.
    pub fn get_last_op(&self) -> OpId {
        *self.op_chain.last().expect("WD info is not initialized")
    }

    /// :449-451 `getOpChain`.
    pub fn get_op_chain(&self) -> &[OpId] {
        &self.op_chain
    }

    /// :453-455 `getInput`.
    pub fn get_input(&self) -> ValueId {
        self.input_value
    }

    /// :457-466 `cleanUpCurrentWdChain` — traverse bottom-up removing
    /// as many (now dead) operations as possible.
    pub fn clean_up_current_wd_chain(&self, rw: &mut PatternRewriter) {
        for &op in self.op_chain.iter().rev() {
            let still_used = rw
                .ctx
                .op(op)
                .results
                .iter()
                .any(|&r| !rw.ctx.users(r).is_empty());
            if still_used {
                break;
            }
            rw.erase_op(op);
        }
    }

    /// :557-559 `hasConstWeights`.
    pub fn has_const_weights(&self, ctx: &IrContext) -> bool {
        ctx.defining_op(self.input_value)
            .map(|d| ctx.op(d).name == DECLARE())
            .unwrap_or(false)
    }

    /// :561-567 `hasScale`/`hasShift`.
    pub fn has_scale(&self) -> bool {
        self.scale.is_some()
    }
    pub fn has_shift(&self) -> bool {
        self.shift.is_some()
    }

    /// :569-589 `isDataBoundPattern` — the WD chain feeds a
    /// data-bound consumer (decode-regime MatMul/FC, or a
    /// batch-1 Convolution).
    pub fn is_data_bound_pattern(&self, ctx: &IrContext) -> bool {
        let mut last_op = self.get_last_op();
        loop {
            let n = ctx.op(last_op).name.clone();
            if n != MULTIPLY()
                && n != SUBTRACT()
                && n != CONVERT()
                && n != AFFINE_RESHAPENAME()
                && n != RESHAPE()
                && n != TRANSPOSE()
            {
                break;
            }
            let Some(user) = single_user(ctx, result_of(ctx, last_op)) else {
                return false;
            };
            last_op = user;
        }
        let n = ctx.op(last_op).name.clone();
        if n == MATMUL() || n == FULLY_CONNECTED() {
            // token_length_regime_utils isDataBoundTokenDim
            let out_shape = ctx.value(result_of(ctx, last_op)).ty.shape.raw().to_vec();
            return out_shape.first().copied().unwrap_or(-1) <= DECODE_MAX_TOKEN_LENGTH;
        }
        if n == CONVOLUTION() {
            let in_shape = ctx
                .value(ctx.op(last_op).operands[0])
                .ty
                .shape
                .raw()
                .to_vec();
            return in_shape.first().copied().unwrap_or(-1) == 1;
        }
        false
    }

    /// :734-785 `isQuantizedConsumedByGather` — the last op's single
    /// use is a Gather (optionally behind a single-use Convert) with
    /// non-const indices, on a SHAVE-supported quantized type (signed
    /// i4/i8 or unsigned u2; i8 additionally requires a ≥32 MB table).
    pub fn is_quantized_consumed_by_gather(&self, ctx: &IrContext) -> bool {
        let elem = match self.low_precision_type {
            Some(t) => t,
            None => return false,
        };
        let is_quantized_type = match elem {
            // signed i4 / i8, unsigned u2
            ElemType::I4 | ElemType::I8 => true,
            _ => false,
        };
        if !is_quantized_type {
            return false;
        }
        let last = self.get_last_op();
        let mut consumer = match single_user(ctx, result_of(ctx, last)) {
            Some(u) => u,
            None => return false,
        };
        if ctx.op(consumer).name == CONVERT() {
            consumer = match single_user(ctx, result_of(ctx, consumer)) {
                Some(u) => u,
                None => return false,
            };
        }
        if ctx.op(consumer).name != GATHER() {
            return false;
        }
        let indices_const = ctx
            .defining_op(ctx.op(consumer).operands[1])
            .map(|d| ctx.op(d).name == DECLARE())
            .unwrap_or(false);
        if indices_const {
            return false;
        }
        if elem == ElemType::I8 {
            // kMinTableSizeForI8 = 32 MB — the blob-size win must
            // outweigh the runtime dequant overhead.
            const K_MIN_TABLE_SIZE_FOR_I8: i64 = 32 * 1024 * 1024;
            let in_ty = ctx.value(self.input_value).ty.clone();
            let table_bytes: i64 = in_ty.shape.raw().iter().map(|&d| d as i64).product::<i64>()
                * (in_ty.elem_type.bit_width() as i64)
                / 8;
            if table_bytes < K_MIN_TABLE_SIZE_FOR_I8 {
                return false;
            }
        }
        true
    }

    /// :591-597 `getInputElemType`/`getLowPrecisionElemType`.
    pub fn get_input_elem_type(&self, ctx: &IrContext) -> ElemType {
        ctx.value(self.input_value).ty.elem_type
    }
    pub fn get_low_precision_elem_type(&self) -> Option<ElemType> {
        self.low_precision_type
    }

    /// :615-629 — static = defined by a const.Declare; dynamic =
    /// anything else (block args and the derived forms).
    pub fn get_static_scale(&self, ctx: &IrContext) -> Option<ValueId> {
        let v = self.scale?;
        if ctx.defining_op(v).map(|d| ctx.op(d).name == DECLARE()) == Some(true) {
            Some(v)
        } else {
            None
        }
    }
    pub fn get_static_shift(&self, ctx: &IrContext) -> Option<ValueId> {
        let v = self.shift?;
        if ctx.defining_op(v).map(|d| ctx.op(d).name == DECLARE()) == Some(true) {
            Some(v)
        } else {
            None
        }
    }
    pub fn get_dynamic_scale(&self, ctx: &IrContext) -> Option<ValueId> {
        let v = self.scale?;
        if ctx.defining_op(v).map(|d| ctx.op(d).name == DECLARE()) == Some(true) {
            None
        } else {
            Some(v)
        }
    }
    pub fn get_dynamic_shift(&self, ctx: &IrContext) -> Option<ValueId> {
        let v = self.shift?;
        if ctx.defining_op(v).map(|d| ctx.op(d).name == DECLARE()) == Some(true) {
            None
        } else {
            Some(v)
        }
    }

    /// :631-637 `getScaleType`/`getShiftType`.
    fn get_scale_type(&self, ctx: &IrContext) -> Option<NdType> {
        self.scale.map(|v| ctx.value(v).ty.clone())
    }
    fn get_shift_type(&self, ctx: &IrContext) -> Option<NdType> {
        self.shift.map(|v| ctx.value(v).ty.clone())
    }

    /// :639-667 `getQuantizedAxisCount` — the number of non-trivial
    /// dims of the broadcast scale/shift shape.
    pub fn get_quantized_axis_count(&self, ctx: &IrContext) -> i64 {
        let count_non_trivial = |shape: &[i64]| shape.iter().filter(|&&d| d != 1).count() as i64;
        if let Some(scale_ty) = self.get_scale_type(ctx) {
            if let Some(shift_ty) = self.get_shift_type(ctx) {
                if let Some(b) = broadcast_eltwise_shape(scale_ty.shape.raw(), shift_ty.shape.raw())
                {
                    return count_non_trivial(&b);
                }
                return 0;
            }
            return count_non_trivial(scale_ty.shape.raw());
        }
        if let Some(shift_ty) = self.get_shift_type(ctx) {
            return count_non_trivial(shift_ty.shape.raw());
        }
        0
    }
}

/// IE::broadcastEltwiseShape(NUMPY) — right-aligned numpy broadcast of
/// two shapes (None on mismatch).
fn broadcast_eltwise_shape(a: &[i64], b: &[i64]) -> Option<Vec<i64>> {
    let n = a.len().max(b.len());
    let mut out = vec![0i64; n];
    for i in 0..n {
        let da = *a.get(a.len() - n + i).unwrap_or(&1);
        let db = *b.get(b.len() - n + i).unwrap_or(&1);
        out[i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return None;
        };
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// weights_dequantize_to_dynamic_dequantize.cpp:20-124 — the shared helpers
// ---------------------------------------------------------------------------

/// :22-40 `isSupportedWeightsElemType`: low-fp or quantile types, or a
/// SIGNED/UNSIGNED (never signless — the DynamicDequantize verifier
/// rejects signless input/zp) integer of width 16/8/4/2.
fn is_supported_weights_elem_type(elem: ElemType) -> bool {
    match elem {
        // this substrate's integer spellings are ov's signed iN /
        // unsigned uN classes (the XML i4/u8 forms) — never signless.
        // The width-2 class (u2/i2) has no ElemType spelling yet — it
        // arrives with the ui4/u2 quantile surface (member G).
        ElemType::I4 | ElemType::I8 | ElemType::I16 | ElemType::U8 | ElemType::U16 => true,
        // low-fp / quantile types are future surface
        _ => false,
    }
}

/// :44-65 `createRankAlignedZeroPoint` — build an integer zero-point
/// constant from the shift constant, reshaped to `input_rank` (dims
/// may be 1) and re-typed at `zp_elem` (the appended
/// `CastElemType<zp>` moveBuffer cast keeps the bytes).
fn create_rank_aligned_zero_point(
    rw: &mut PatternRewriter,
    loc: &str,
    shift_const: OpId,
    zp_elem: ElemType,
    input_rank: usize,
) -> Result<ValueId, String> {
    let shift_ty = rw.ctx.value(result_of(rw.ctx, shift_const)).ty.clone();
    let shift_shape = shift_ty.shape.raw().to_vec();
    if shift_shape.len() > input_rank {
        return Err(format!(
            "Shift rank {} exceeds input rank {input_rank}; cannot build zero-point",
            shift_shape.len()
        ));
    }
    let mut aligned: Vec<i64> = vec![1; input_rank];
    let offset = input_rank - shift_shape.len();
    for (i, &d) in shift_shape.iter().enumerate() {
        aligned[offset + i] = d;
    }
    let new_ty = NdType::new(
        crate::vpux::ir::types::Shape(aligned),
        shift_ty.order,
        zp_elem,
        shift_ty.mem_kind,
    );
    let new = rw.create_before(shift_const, DECLARE(), vec![], vec![new_ty]);
    rw.ctx.op_mut(new).loc = Some(format!("{loc}.ddq_zp"));
    clone_const_payload(rw.ctx, new, shift_const);
    // CastElemType<zp_elem> over the shift's content: moveBuffer — the
    // bytes keep the shift's storage element.
    if shift_ty.elem_type != zp_elem {
        rw.ctx.set_attr(
            new,
            "storage_elem",
            Attribute::Str(shift_ty.elem_type.name().to_string()),
        );
    }
    Ok(result_of(rw.ctx, new))
}

/// :72-79 `createImplicitUnitScale` — an implicit splat-1.0 scale
/// shaped per-output-channel (dim 0 = the raw weights' leading dim,
/// the New Weight Table ScaleTable builder's invariant; a fully
/// collapsed [1,1,...] shape breaks it even though the splat VALUE is
/// identical).
fn create_implicit_unit_scale(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    dst_type: ElemType,
    raw_weights: ValueId,
) -> ValueId {
    let w_ty = rw.ctx.value(raw_weights).ty.clone();
    let mut scale_shape = vec![1i64; w_ty.shape.raw().len()];
    scale_shape[0] = w_ty.shape.raw()[0];
    let new_ty = NdType::new(
        crate::vpux::ir::types::Shape(scale_shape),
        w_ty.order,
        dst_type,
        w_ty.mem_kind,
    );
    let elem_bytes = (dst_type.bit_width() / 8) as usize;
    let total: usize = new_ty.shape.raw().iter().map(|&d| d as usize).product();
    let one = match dst_type {
        ElemType::F32 => 1.0f32.to_le_bytes().to_vec(),
        _ => crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(1.0)
            .to_le_bytes()
            .to_vec(),
    };
    let bytes: Vec<u8> = one
        .repeat(total.max(1))
        .into_iter()
        .take(total.max(1) * elem_bytes)
        .collect();
    let new = rw.create_before(anchor, DECLARE(), vec![], vec![new_ty]);
    rw.ctx.op_mut(new).loc = Some(format!("{loc}.ddq_scale"));
    rw.ctx
        .set_attr(new, "content", Attribute::Bytes(bytes.clone().into()));
    rw.ctx
        .set_attr(new, "content_bytes", Attribute::Bytes(bytes.into()));
    result_of(rw.ctx, new)
}

/// :86-124 `finishDynamicDequantizeRewrite` — finalize a matched WD
/// chain into an IE.DynamicDequantize (shared by the const and
/// block-arg rewriters).
fn finish_dynamic_dequantize_rewrite(
    rw: &mut PatternRewriter,
    wd_info: &WeightsDequantizeStructureInfo,
    raw_weights: ValueId,
    zp_elem_type: ElemType,
) -> Result<bool, String> {
    let last_op = wd_info.get_last_op();
    let loc = rw.ctx.op(last_op).loc.clone().unwrap_or_default();
    let dst_type = rw.ctx.value(result_of(rw.ctx, last_op)).ty.elem_type;
    let raw_rank = rw.ctx.value(raw_weights).ty.shape.raw().len();

    // The optional integer zero point (rank-aligned to the input).
    let mut zp_value: Option<ValueId> = None;
    if let Some(static_shift) = wd_info.get_static_shift(rw.ctx) {
        let Some(shift_const) = rw.ctx.defining_op(static_shift) else {
            // Non-const shift; cannot build integer ZP.
            return Ok(false);
        };
        if rw.ctx.op(shift_const).name != DECLARE() {
            return Ok(false);
        }
        zp_value = Some(create_rank_aligned_zero_point(
            rw,
            &loc,
            shift_const,
            zp_elem_type,
            raw_rank,
        )?);
    }

    // The scale operand is mandatory: a shift-only chain (no Multiply)
    // has no static scale — synthesize the implicit splat-1.0 one.
    let scale_value = match wd_info.get_static_scale(rw.ctx) {
        Some(s) => s,
        None => create_implicit_unit_scale(rw, last_op, &loc, dst_type, raw_weights),
    };

    let mut operands = vec![raw_weights, scale_value];
    if let Some(zp) = zp_value {
        operands.push(zp);
    }
    let out_ty = rw.ctx.value(result_of(rw.ctx, last_op)).ty.clone();
    let dyn_deq = rw.create_before(last_op, DYNAMIC_DEQUANTIZE(), operands, vec![out_ty]);
    rw.ctx.op_mut(dyn_deq).loc = Some(format!("{loc}.ddq"));
    rw.ctx.set_attr(
        dyn_deq,
        "dst_elem_type",
        Attribute::Str(dst_type.name().to_string()),
    );

    // Mark the op for the DynDeq -> FakeQuantize bridge pass
    // (:116-118): data-bound patterns and non-i2 element types.
    let mark = wd_info.is_data_bound_pattern(rw.ctx)
        || !(zp_elem_type.is_integer() && zp_elem_type.bit_width() == 2);
    if mark {
        rw.ctx
            .set_attr(dyn_deq, "weights_import_dyn_dequant", Attribute::Unit);
    }

    let ddq_result = result_of(rw.ctx, dyn_deq);
    rw.ctx
        .replace_all_uses_with(result_of(rw.ctx, last_op), ddq_result);
    wd_info.clean_up_current_wd_chain(rw);
    Ok(true)
}

// ---------------------------------------------------------------------------
// The set-2 rewriters (weights_dequantize_to_dynamic_dequantize.cpp:130-252)
// ---------------------------------------------------------------------------

/// :130-202 `WeightsDequantizeToDynamicDequantizeConstRewriter` — the
/// compile-time-weights arm: rebuilds the matched const.Declare at its
/// raw (base) element type and replaces the chain with a
/// DynamicDequantize over it.
struct WeightsDequantizeToDynamicDequantizeConstRewriter;

impl RewritePattern for WeightsDequantizeToDynamicDequantizeConstRewriter {
    fn name(&self) -> &'static str {
        "weights-dequantize-to-dynamic-dequantize-const"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/weights_dequantize_to_dynamic_dequantize.cpp:130-202"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DECLARE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // the driver hands every collected root to every pattern —
        // self-guard the root (mlir OpRewritePattern<Const::DeclareOp>)
        if rw.ctx.op(op).name != DECLARE() {
            return Ok(false);
        }
        let Some(wd_info) = WeightsDequantizeStructureInfo::create_from_declare(rw.ctx, op, None)
        else {
            return Ok(false);
        };
        let zp_elem_type = match get_true_elem_type(rw.ctx, op) {
            Some(t) => t,
            None => return Ok(false),
        };
        if !is_supported_weights_elem_type(zp_elem_type) {
            return Ok(false);
        }
        if wd_info.get_dynamic_scale(rw.ctx).is_some() {
            // Can't create DynamicDequantize with dynamic scale.
            return Ok(false);
        }
        if wd_info.is_quantized_consumed_by_gather(rw.ctx) {
            // WD chain feeds a Gather op; deferring to native
            // DynamicDequantize path.
            return Ok(false);
        }
        if rw.ctx.users(result_of(rw.ctx, op)).is_empty() {
            return Ok(false);
        }
        // The chain may have no Multiply at all: a per-channel scale of
        // exactly 1.0 is folded away by IE::MultiplyOp::fold() before
        // this rewriter ever runs.

        let last_op = wd_info.get_last_op();
        let loc = rw.ctx.op(last_op).loc.clone().unwrap_or_default();

        // :179-190 — the raw re-cast declare: the base content element
        // (quantile/NF4 handling is future surface; the plain base
        // element is this substrate's storage_elem), re-typed at the
        // raw element over the same byte window.
        let raw_weights_elem_type = zp_elem_type;
        let orig_ty = rw.ctx.value(result_of(rw.ctx, op)).ty.clone();
        let raw_ty = NdType::new(
            orig_ty.shape.clone(),
            orig_ty.order,
            raw_weights_elem_type,
            orig_ty.mem_kind,
        );
        let raw_declare = rw.create_before(op, DECLARE(), vec![], vec![raw_ty]);
        rw.ctx.op_mut(raw_declare).loc = Some(loc);
        clone_const_payload(rw.ctx, raw_declare, op);
        // [#const.CastElemType<raw>]: moveBuffer keeps the base bytes —
        // clone_const_payload copies only the content window, so the
        // raw declare carries no storage_elem (the storage IS its
        // result type).

        finish_dynamic_dequantize_rewrite(
            rw,
            &wd_info,
            result_of(rw.ctx, raw_declare),
            zp_elem_type,
        )
    }
}

/// :208-252 `WeightsDequantizeToDynamicDequantizeBlockArgumentRewriter`
/// — the weights-as-input arm (IE.Convert root): the per-group
/// (quantizedAxisCount >= 2) block-argument chains.
struct WeightsDequantizeToDynamicDequantizeBlockArgumentRewriter;

impl RewritePattern for WeightsDequantizeToDynamicDequantizeBlockArgumentRewriter {
    fn name(&self) -> &'static str {
        "weights-dequantize-to-dynamic-dequantize-block-arg"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/weights_dequantize_to_dynamic_dequantize.cpp:208-252"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(CONVERT())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // the driver hands every collected root to every pattern —
        // self-guard the root (mlir OpRewritePattern<IE::ConvertOp>)
        if rw.ctx.op(op).name != CONVERT() {
            return Ok(false);
        }
        let Some(wd_info) = WeightsDequantizeStructureInfo::create_from_convert(rw.ctx, op, None)
        else {
            return Ok(false);
        };
        let input_elem_type = match get_true_elem_type(rw.ctx, op) {
            Some(t) => t,
            None => return Ok(false),
        };
        // Keep parity with the historical WD->FQ supported-type
        // whitelist.
        if !is_supported_weights_elem_type(input_elem_type) {
            return Ok(false);
        }
        if wd_info.get_dynamic_scale(rw.ctx).is_some()
            || wd_info.get_dynamic_shift(rw.ctx).is_some()
        {
            // Dynamic scale or shift; cannot produce compile-time DynDeq.
            return Ok(false);
        }
        if wd_info.get_static_scale(rw.ctx).is_none() && wd_info.get_static_shift(rw.ctx).is_none()
        {
            // No static scale or shift; cannot produce DynDeq.
            return Ok(false);
        }
        if wd_info.get_quantized_axis_count(rw.ctx) < 2 {
            // Per-tensor or per-channel; handled by const rewriter.
            return Ok(false);
        }
        finish_dynamic_dequantize_rewrite(rw, &wd_info, rw.ctx.op(op).operands[0], input_elem_type)
    }
}

// ---------------------------------------------------------------------------
// The set-1 / set-3 no-fire gates (loud, never silent)
// ---------------------------------------------------------------------------

/// The config defaults the gates read. Both options are declared
/// `false` (VPU/passes.td:2488-2496, :2494) and only
/// SetTargetIndependentPassOptions (a VPU-pipeline member, AFTER the
/// IE pipeline) ever writes them — at initial-low-precision time both
/// read false on the module.
const ASYMMETRIC_PER_CHANNEL_ZP_SUPPORTED: bool = false;
const ENABLE_WEIGHTS_DYNAMIC_DEQUANTIZATION: bool = false;

/// decompose_multi_zp_quantization_pattern.cpp:103-208 — the pattern
/// ops `initializePatternOps` extracts from a WD chain (the structure
/// both set-1 rewriters need before their shape gates).
#[allow(dead_code)] // the set-2 rewriter fields the shape gates read; the recorded-gap arms do not
struct DecomposePatternOps {
    weights: OpId,
    subtract: OpId,
    multiply: OpId,
    matmul: OpId,
    #[allow(dead_code)]
    transpose: Option<OpId>,
    #[allow(dead_code)]
    activation: ValueId,
    #[allow(dead_code)]
    scale: ValueId,
    #[allow(dead_code)]
    zero_point: ValueId,
}

/// :103-181 `initializePatternOps<ConcreteOp>` — returns Some when the
/// chain has exactly the Declare/Convert front, one Subtract, one
/// Multiply, and lands (through an optional Transpose and
/// Convert/AffineReshape/Reshape) at a MatMul/FullyConnected.
fn initialize_pattern_ops(
    ctx: &IrContext,
    wd_info: &WeightsDequantizeStructureInfo,
    front: OpName,
) -> Option<DecomposePatternOps> {
    let chain = wd_info.get_op_chain();
    let mut subtract: Option<OpId> = None;
    let mut multiply: Option<OpId> = None;
    let mut weights: Option<OpId> = None;
    for (i, &op) in chain.iter().enumerate() {
        if i == 0 {
            if ctx.op(op).name != front {
                return None;
            }
            weights = Some(op);
            continue;
        }
        match ctx.op(op).name.clone() {
            n if n == SUBTRACT() => {
                if subtract.is_some() {
                    return None;
                }
                subtract = Some(op);
            }
            n if n == MULTIPLY() => {
                if multiply.is_some() {
                    return None;
                }
                multiply = Some(op);
            }
            _ => {}
        }
    }
    let last_op = wd_info.get_last_op();
    let mut user = single_user(ctx, result_of(ctx, last_op))?;
    let mut transpose = None;
    if ctx.op(user).name == TRANSPOSE() {
        transpose = Some(user);
        user = single_user(ctx, result_of(ctx, user))?;
    }
    while ctx.op(user).name == CONVERT()
        || ctx.op(user).name == AFFINE_RESHAPENAME()
        || ctx.op(user).name == RESHAPE()
    {
        user = single_user(ctx, result_of(ctx, user))?;
    }
    if ctx.op(user).name != MATMUL() && ctx.op(user).name != FULLY_CONNECTED() {
        return None;
    }
    let weights = weights?;
    let subtract = subtract?;
    let multiply = multiply?;
    let activation = if ctx.op(user).operands[0] == result_of(ctx, last_op) {
        ctx.op(user).operands[1]
    } else {
        ctx.op(user).operands[0]
    };
    let zero_point = if ctx.op(subtract).operands[0] == result_of(ctx, weights) {
        ctx.op(subtract).operands[1]
    } else {
        ctx.op(subtract).operands[0]
    };
    let scale = if ctx.op(multiply).operands[0] == result_of(ctx, subtract) {
        ctx.op(multiply).operands[1]
    } else {
        ctx.op(multiply).operands[0]
    };
    Some(DecomposePatternOps {
        weights,
        subtract,
        multiply,
        matmul: user,
        transpose,
        activation,
        scale,
        zero_point,
    })
}

/// decompose_multi_zp_quantization_pattern.cpp:183-208
/// `matchWeightsDequantizePattern` + the GroupWise (:334-381) and
/// PerChannel (:271-298) shape gates — TRUE means a set-1 rewriter
/// WOULD fire (the rewrite bodies are recorded gaps; the executor
/// errors loudly).
fn decompose_multi_zp_would_fire(ctx: &IrContext, orig: OpId, front: OpName) -> bool {
    let wd_info = if front == CONVERT() {
        WeightsDequantizeStructureInfo::create_from_convert(ctx, orig, None)
    } else {
        WeightsDequantizeStructureInfo::create_from_declare(ctx, orig, None)
    };
    let Some(wd_info) = wd_info else {
        return false;
    };
    let true_elem = get_true_elem_type(ctx, orig);
    let is_i2 = true_elem
        .map(|t| t.is_integer() && t.bit_width() == 2)
        .unwrap_or(false);

    // PerChannel (Convert roots only) is gated FIRST in its
    // matchAndRewrite (:275-279) on the
    // enable-weights-dynamic-dequantization config — false at this
    // pipeline point (VPU/passes.td default;
    // SetTargetIndependentPassOptions has not run), so the per-channel
    // rewriter always declines here. The group-wise rewriters (no such
    // gate) get the shape gates below.

    // :192-197 — asymmetric per-channel ZP supported + const weights
    // (or non-i2) skips decomposition.
    if ASYMMETRIC_PER_CHANNEL_ZP_SUPPORTED && (wd_info.has_const_weights(ctx) || !is_i2) {
        return false;
    }
    // :199-201 — non-data-bound i2 groupwise prefill declines.
    if !wd_info.is_data_bound_pattern(ctx) && is_i2 {
        return false;
    }
    let Some(pattern_ops) = initialize_pattern_ops(ctx, &wd_info, front) else {
        return false;
    };
    // GroupWise gates (:360-367): 3D weights/zp/scale and a
    // per-channel zp (B dim != 1).
    let is_3d = |v: Option<ValueId>| {
        v.map(|v| ctx.value(v).ty.shape.raw().len() == 3)
            .unwrap_or(false)
    };
    let out_3d = ctx.value(result_of(ctx, orig)).ty.shape.raw().len() == 3;
    if !out_3d || !is_3d(Some(pattern_ops.zero_point)) || !is_3d(Some(pattern_ops.scale)) {
        return false;
    }
    let zp_shape = ctx.value(pattern_ops.zero_point).ty.shape.raw().to_vec();
    if zp_shape.get(1).copied().unwrap_or(1) == 1 {
        // ZP is not per-channel. Skipping decomposing.
        return false;
    }
    true
}

/// consolidate_weights_dequantization.cpp:349-415 — the
/// WeightsDequantizeRewriter match gates (both roots): TRUE means a
/// set-3 rewrite WOULD fire (the static/dynamic bodies are recorded
/// gaps; the executor errors loudly).
fn consolidate_would_fire(ctx: &IrContext, orig: OpId, front: OpName) -> bool {
    for user in value_users(ctx, result_of(ctx, orig)) {
        let Some(wd_info) = (if front == CONVERT() {
            WeightsDequantizeStructureInfo::create_from_convert(ctx, orig, Some(user))
        } else {
            WeightsDequantizeStructureInfo::create_from_declare(ctx, orig, Some(user))
        }) else {
            continue;
        };
        // :363-369 — no scale and no shift: leave for
        // FuseConvertWithQuantize / QuantizeCast.
        if !wd_info.has_scale() && !wd_info.has_shift() {
            continue;
        }
        // :370-377 — the static/dynamic combination check.
        if wd_info.has_scale() && wd_info.has_shift() {
            let ok = (wd_info.get_dynamic_scale(ctx).is_some()
                && wd_info.get_dynamic_shift(ctx).is_some())
                || (wd_info.get_static_scale(ctx).is_some()
                    && wd_info.get_static_shift(ctx).is_some())
                || (wd_info.get_dynamic_scale(ctx).is_some()
                    && wd_info.get_static_shift(ctx).is_some());
            if !ok {
                continue;
            }
        }
        let quant_params_as_input =
            wd_info.get_dynamic_scale(ctx).is_some() || wd_info.get_dynamic_shift(ctx).is_some();
        // :384-388 — per-axis const weights feeding a Gather go to the
        // dynamic arm.
        if !quant_params_as_input
            && front == DECLARE()
            && wd_info.is_quantized_consumed_by_gather(ctx)
        {
            return true;
        }
        if !quant_params_as_input {
            // staticMatchAndRewrite's gates: the supported input
            // element classes (:93-97).
            if let Some(t) = get_true_elem_type(ctx, orig) {
                let supported = matches!(
                    t,
                    ElemType::I4 | ElemType::I8 | ElemType::I16 | ElemType::U8 | ElemType::U16
                );
                if supported {
                    return true;
                }
            }
            continue;
        }
        // :395-403 — dynamic scale with const weights declines; the
        // enable-weights-dynamic-dequantization config (false here)
        // declines the rest.
        if front == DECLARE() {
            continue;
        }
        if !ENABLE_WEIGHTS_DYNAMIC_DEQUANTIZATION {
            continue;
        }
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// The executor (initial_low_precision_transformations_pipeline_rewriter_
// executor.cpp:54-71 + the arch37xx strategy)
// ---------------------------------------------------------------------------

pub struct InitialLowPrecisionTransformationsPipelineRewriterExecutorPass;

impl Pass for InitialLowPrecisionTransformationsPipelineRewriterExecutorPass {
    fn name(&self) -> &'static str {
        "IE.arch37xx.initial-low-precision-transformations"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/initial_low_precision_transformations_pipeline_rewriter_executor.cpp:54-71 + \
         NPU37XX/dialect/IE/impl/initial_low_precision_transformations_pipeline_strategy.cpp:12-18"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        const PASS: &str = "IE.arch37xx.initial-low-precision-transformations";
        for body in func_bodies(module) {
            // The no-fire tripwires (the honest-gap discipline) —
            // BENEFIT-ORDERED like the reference's single worklist: for
            // any one root op the sets try in benefit order
            // (decompose-multi-zp = 2, weights-dequantize = 1,
            // consolidate = 0), so set 1 is checked BEFORE the greedy
            // loop (it would pre-empt set 2 on the same op) and set 3
            // AFTER it (set 2 consumes every chain it matches first —
            // the pinned graph's lm_head chain is exactly this case:
            // set-3's gates pass on the raw WD form, but set 2 rewrites
            // it before set 3 ever sees it). A would-fire errors loudly
            // rather than silently missing the rewrite.
            fn decompose_tripwire(
                module: &IrContext,
                body: crate::vpux::ir::BlockId,
            ) -> Result<(), PassError> {
                for op in module.walk_block(body) {
                    let n = module.op(op).name.clone();
                    let loc = module.op(op).loc.clone().unwrap_or_default();
                    if n == DECLARE() && decompose_multi_zp_would_fire(module, op, DECLARE()) {
                        return Err(PassError {
                            pass: "IE.arch37xx.initial-low-precision-transformations",
                            message: format!(
                                "decompose-multi-zp-quantization would fire on const.Declare {loc} — \
                                 the rewrite is a recorded gap ({})",
                                ILP_GAPS[1]
                            ),
                        });
                    }
                    if n == CONVERT() && decompose_multi_zp_would_fire(module, op, CONVERT()) {
                        return Err(PassError {
                            pass: "IE.arch37xx.initial-low-precision-transformations",
                            message: format!(
                                "decompose-multi-zp-quantization would fire on IE.Convert {loc} — \
                                 the rewrite is a recorded gap ({})",
                                ILP_GAPS[1]
                            ),
                        });
                    }
                }
                Ok(())
            }
            fn consolidate_tripwire(
                module: &IrContext,
                body: crate::vpux::ir::BlockId,
            ) -> Result<(), PassError> {
                for op in module.walk_block(body) {
                    let n = module.op(op).name.clone();
                    let loc = module.op(op).loc.clone().unwrap_or_default();
                    if n == DECLARE() && consolidate_would_fire(module, op, DECLARE()) {
                        return Err(PassError {
                            pass: "IE.arch37xx.initial-low-precision-transformations",
                            message: format!(
                                "consolidate-weights-dequantization would fire on const.Declare {loc} — \
                                 the rewrite is a recorded gap ({})",
                                ILP_GAPS[2]
                            ),
                        });
                    }
                    if n == CONVERT() && consolidate_would_fire(module, op, CONVERT()) {
                        return Err(PassError {
                            pass: "IE.arch37xx.initial-low-precision-transformations",
                            message: format!(
                                "consolidate-weights-dequantization would fire on IE.Convert {loc} — \
                                 the rewrite is a recorded gap ({})",
                                ILP_GAPS[3]
                            ),
                        });
                    }
                }
                Ok(())
            }
            decompose_tripwire(module, body)?;
            // The strategy's three sets at benefit levels [2,1,0]
            // (getBenefitLevels(3)); set 2 is the translated arm.
            let mut set = PatternSet::new();
            set.add(Box::new(WeightsDequantizeToDynamicDequantizeConstRewriter)); // benefit 1
            set.add(Box::new(
                WeightsDequantizeToDynamicDequantizeBlockArgumentRewriter,
            )); // benefit 1
                // kNoLimit (executor.cpp:64-67): "quantization-like
                // patterns are converted to FQ. thus, we have to run
                // forever until convergence" — the substrate's driver is a
                // bounded fixpoint; 100 rounds is far past convergence for
                // this set (the chain rewrite is strictly structure-removing).
                // The fold-on-change driver variant: this executor sits at
                // the PostImport canonicalizer's fold fixed point (both
                // compilers' — the reference's own canonicalizer runs
                // immediately before at pipelines.cpp:205-206), so a
                // no-change round has nothing left to fold.
            drivers::apply_patterns_greedily_fold_on_change(module, body, set, 100).map_err(
                |e| PassError {
                    pass: PASS,
                    message: e,
                },
            )?;
            decompose_tripwire(module, body)?;
            consolidate_tripwire(module, body)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    fn ty(shape: &[i64], elem: ElemType) -> NdType {
        NdType::new(
            Shape(shape.to_vec()),
            DimsOrder::from_num_dims(shape.len()),
            elem,
            MemoryKind::DDR,
        )
    }

    /// The member-11 LLM form: a folded weight const (f16 result over an
    /// i4 base — the `storage_elem` the canonicalizer's convert fold
    /// stamps), a const scale [OC,G,1], a Multiply, an AffineReshape,
    /// and the MatMul consumer.
    #[test]
    fn const_chain_becomes_dynamic_dequantize() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);

        let w = b.create(
            DECLARE(),
            vec![],
            vec![ty(&[8, 2, 16], ElemType::F16)],
            body,
        );
        b.ctx()
            .set_attr(w, "content_bytes", Attribute::Bytes(vec![0u8; 64].into()));
        b.ctx()
            .set_attr(w, "storage_elem", Attribute::Str("i4".into()));
        let s = b.create(DECLARE(), vec![], vec![ty(&[8, 2, 1], ElemType::F16)], body);
        b.ctx()
            .set_attr(s, "content_bytes", Attribute::Bytes(vec![0u8; 16].into()));
        let wv = b.ctx().op(w).results[0];
        let sv = b.ctx().op(s).results[0];
        let m = b.create(
            MULTIPLY(),
            vec![wv, sv],
            vec![ty(&[8, 2, 16], ElemType::F16)],
            body,
        );
        let mv = b.ctx().op(m).results[0];
        let ar = b.create(
            AFFINE_RESHAPENAME(),
            vec![mv],
            vec![ty(&[8, 32], ElemType::F16)],
            body,
        );
        let arv = b.ctx().op(ar).results[0];
        let lhs = b.create(DECLARE(), vec![], vec![ty(&[1, 32], ElemType::F16)], body);
        b.ctx()
            .set_attr(lhs, "content_bytes", Attribute::Bytes(vec![0u8; 32].into()));
        let lhsv = b.ctx().op(lhs).results[0];
        let mm = b.create(
            MATMUL(),
            vec![lhsv, arv],
            vec![ty(&[1, 8], ElemType::F16)],
            body,
        );
        let mmv = b.ctx().op(mm).results[0];
        b.create(OpName::new("func", "return"), vec![mmv], vec![], body);

        let mut pass = InitialLowPrecisionTransformationsPipelineRewriterExecutorPass;
        pass.run(&mut ctx, &PassContext::default())
            .expect("the pass runs");

        let names: Vec<String> = ctx
            .walk_block(body)
            .into_iter()
            .map(|o| ctx.op(o).name.to_string())
            .collect();
        // the chain is replaced by ONE DynamicDequantize carrying the
        // weights_import marker; the old folded declare, the Multiply
        // and the AffineReshape are cleaned up (the raw declare and the
        // scale const remain).
        assert_eq!(
            names
                .iter()
                .filter(|n| n.as_str() == "IE.DynamicDequantize")
                .count(),
            1,
            "one DynamicDequantize: {names:?}"
        );
        assert_eq!(
            names.iter().filter(|n| n.as_str() == "IE.Multiply").count(),
            0
        );
        assert_eq!(
            names
                .iter()
                .filter(|n| n.as_str() == "const.Declare")
                .count(),
            3
        );
        let ddq = ctx
            .walk_block(body)
            .into_iter()
            .find(|o| ctx.op(*o).name == DYNAMIC_DEQUANTIZE())
            .unwrap();
        assert!(ctx.get_attr(ddq, "weights_import_dyn_dequant").is_some());
        // the raw declare is re-typed at the base element
        let raw = ctx.defining_op(ctx.op(ddq).operands[0]).unwrap();
        assert_eq!(ctx.value(ctx.op(raw).results[0]).ty.elem_type, ElemType::I4);
        assert_eq!(
            ctx.value(ctx.op(raw).results[0]).ty.shape.raw(),
            &[8, 2, 16]
        );
        // the MatMul now consumes the DynDeq result (through the
        // surviving AffineReshape)
        assert_eq!(ctx.users(ctx.op(ddq).results[0]).len(), 1);
        let _ = func;
    }

    /// A shift-only const chain (no Multiply): the implicit unit scale
    /// is synthesized and the zp rides as the third operand
    /// (createRankAlignedZeroPoint re-types the shift const).
    #[test]
    fn shift_only_chain_gets_zp_and_unit_scale() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);

        let w = b.create(DECLARE(), vec![], vec![ty(&[8, 4], ElemType::F16)], body);
        b.ctx()
            .set_attr(w, "content_bytes", Attribute::Bytes(vec![0u8; 16].into()));
        b.ctx()
            .set_attr(w, "storage_elem", Attribute::Str("u8".into()));
        let zp = b.create(DECLARE(), vec![], vec![ty(&[8, 1], ElemType::F16)], body);
        b.ctx()
            .set_attr(zp, "content_bytes", Attribute::Bytes(vec![0u8; 8].into()));
        let wv = b.ctx().op(w).results[0];
        let zpv = b.ctx().op(zp).results[0];
        let sub = b.create(
            SUBTRACT(),
            vec![wv, zpv],
            vec![ty(&[8, 4], ElemType::F16)],
            body,
        );
        let subv = b.ctx().op(sub).results[0];
        let lhs = b.create(DECLARE(), vec![], vec![ty(&[1, 4], ElemType::F16)], body);
        b.ctx()
            .set_attr(lhs, "content_bytes", Attribute::Bytes(vec![0u8; 4].into()));
        let lhsv = b.ctx().op(lhs).results[0];
        let mm = b.create(
            MATMUL(),
            vec![lhsv, subv],
            vec![ty(&[1, 8], ElemType::F16)],
            body,
        );
        let mmv = b.ctx().op(mm).results[0];
        b.create(OpName::new("func", "return"), vec![mmv], vec![], body);

        let mut pass = InitialLowPrecisionTransformationsPipelineRewriterExecutorPass;
        pass.run(&mut ctx, &PassContext::default())
            .expect("the pass runs");

        let ddq = ctx
            .walk_block(body)
            .into_iter()
            .find(|o| ctx.op(*o).name == DYNAMIC_DEQUANTIZE())
            .expect("the shift-only chain converts");
        // operands: raw weights, unit scale, rank-aligned zp
        assert_eq!(ctx.op(ddq).operands.len(), 3);
        let zp_op = ctx.defining_op(ctx.op(ddq).operands[2]).unwrap();
        assert_eq!(
            ctx.value(ctx.op(zp_op).results[0]).ty.elem_type,
            ElemType::U8
        );
        assert_eq!(ctx.value(ctx.op(zp_op).results[0]).ty.shape.raw(), &[8, 1]);
        assert_eq!(
            ctx.get_attr(zp_op, "storage_elem").and_then(|a| a.as_str()),
            Some("f16"),
            "the zp keeps the f16 byte storage (moveBuffer)"
        );
        let scale_op = ctx.defining_op(ctx.op(ddq).operands[1]).unwrap();
        // per-output-channel splat-1.0 shape [OC, 1]
        assert_eq!(
            ctx.value(ctx.op(scale_op).results[0]).ty.shape.raw(),
            &[8, 1]
        );
    }

    /// An unsupported base element (f32 base, f16 result — a plain
    /// float downcast) declines: no DynamicDequantize is built.
    #[test]
    fn unsupported_base_elem_declines() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let w = b.create(DECLARE(), vec![], vec![ty(&[4, 4], ElemType::F16)], body);
        b.ctx()
            .set_attr(w, "content_bytes", Attribute::Bytes(vec![0u8; 32].into()));
        b.ctx()
            .set_attr(w, "storage_elem", Attribute::Str("f32".into()));
        let s = b.create(DECLARE(), vec![], vec![ty(&[4, 1], ElemType::F16)], body);
        b.ctx()
            .set_attr(s, "content_bytes", Attribute::Bytes(vec![0u8; 8].into()));
        let wv = b.ctx().op(w).results[0];
        let sv = b.ctx().op(s).results[0];
        let m = b.create(
            MULTIPLY(),
            vec![wv, sv],
            vec![ty(&[4, 4], ElemType::F16)],
            body,
        );
        let mv = b.ctx().op(m).results[0];
        b.create(OpName::new("func", "return"), vec![mv], vec![], body);

        let mut pass = InitialLowPrecisionTransformationsPipelineRewriterExecutorPass;
        pass.run(&mut ctx, &PassContext::default())
            .expect("the pass runs");
        assert!(ctx
            .walk_block(body)
            .into_iter()
            .all(|o| ctx.op(o).name != DYNAMIC_DEQUANTIZE()));
    }
}
