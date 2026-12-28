//! The IE dialect op surface (wave 4): typed accessors + builders for the
//! ops the translated IE passes match and create, transcribed from the
//! tablegen builders in `npu_compiler/src/vpux_compiler/tblgen/vpux/
//! compiler/dialect/IE/ops/*.td` + their semantic .cpp
//! (`dialect/IE/IR/ops.cpp`). Each helper cites the .td def it mirrors.

use crate::vpux::ir::rewriter::PatternRewriter;
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};

pub const MATMUL: fn() -> OpName = || OpName::new("IE", "MatMul");
pub const SOFTMAX: fn() -> OpName = || OpName::new("IE", "SoftMax");
pub const RESHAPE: fn() -> OpName = || OpName::new("IE", "Reshape");
pub const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
pub const MULTIPLY: fn() -> OpName = || OpName::new("IE", "Multiply");
pub const SIGMOID: fn() -> OpName = || OpName::new("IE", "Sigmoid");
pub const SWISH: fn() -> OpName = || OpName::new("IE", "Swish");
pub const VARIADIC_SPLIT: fn() -> OpName = || OpName::new("IE", "VariadicSplit");
pub const STRIDED_SLICE: fn() -> OpName = || OpName::new("IE", "StridedSlice");
pub const FULLY_CONNECTED: fn() -> OpName = || OpName::new("IE", "FullyConnected");
pub const PERMUTE_CAST: fn() -> OpName = || OpName::new("IE", "PermuteCast");
pub const CONVOLUTION: fn() -> OpName = || OpName::new("IE", "Convolution");
pub const REORDER: fn() -> OpName = || OpName::new("IE", "Reorder");

/// `IE::PostOpAttr` (ops_interfaces.cpp:186-242 `attributizePostOp`'s
/// product) — the activation the LayerWithPostOp ops carry as the
/// `post_op` attr. The substrate stores the attr's MLIR PRINT FORM
/// (`#IE.Relu<>`, ...) as an Opaque under the same "post_op" key, with
/// the parameterized fields as sibling attrs (the one-key-per-.td-
/// parameter convention, cf. the PPE form note in dialect/vpu/nce.rs).
#[derive(Clone, PartialEq, Debug)]
pub enum PostOpAttr {
    Relu,
    LeakyRelu { negative_slope: f64 },
    PRelu,
    Tanh,
    Sigmoid,
    Swish { beta: f64 },
    Gelu,
    Exp,
    HSwish,
}

impl PostOpAttr {
    /// The MLIR print form (the spelling the reference dumps carry).
    pub fn print_form(&self) -> String {
        match self {
            PostOpAttr::Relu => "#IE.Relu<>".into(),
            PostOpAttr::LeakyRelu { .. } => "#IE.LeakyRelu<>".into(),
            PostOpAttr::PRelu => "#IE.PRelu<>".into(),
            PostOpAttr::Tanh => "#IE.Tanh<>".into(),
            PostOpAttr::Sigmoid => "#IE.Sigmoid<>".into(),
            PostOpAttr::Swish { .. } => "#IE.Swish<>".into(),
            PostOpAttr::Gelu => "#IE.Gelu<>".into(),
            PostOpAttr::Exp => "#IE.Exp<>".into(),
            PostOpAttr::HSwish => "#IE.HSwish<>".into(),
        }
    }

    /// setPostOpAttr (ops_interfaces.cpp) — the print form under
    /// "post_op" + the parameterized fields as sibling attrs.
    pub fn set_on(&self, ctx: &mut IrContext, op: OpId) {
        ctx.set_attr(op, "post_op", Attribute::Opaque(self.print_form()));
        if let PostOpAttr::LeakyRelu { negative_slope } = self {
            ctx.set_attr(
                op,
                "post_op_negative_slope",
                Attribute::Float(*negative_slope),
            );
        }
        if let PostOpAttr::Swish { beta } = self {
            ctx.set_attr(op, "post_op_beta", Attribute::Float(*beta));
        }
    }

    /// getPostOp (ops_interfaces.cpp) — parse the substrate attr form
    /// back; None when the op carries no post_op.
    pub fn get(ctx: &IrContext, op: OpId) -> Option<PostOpAttr> {
        let form = match ctx.get_attr(op, "post_op") {
            Some(Attribute::Opaque(s)) => s.clone(),
            Some(_) => return None,
            None => return None,
        };
        let slope = match ctx.get_attr(op, "post_op_negative_slope") {
            Some(Attribute::Float(f)) => Some(*f),
            _ => None,
        };
        let beta = match ctx.get_attr(op, "post_op_beta") {
            Some(Attribute::Float(f)) => Some(*f),
            _ => None,
        };
        match form.as_str() {
            "#IE.Relu<>" => Some(PostOpAttr::Relu),
            "#IE.LeakyRelu<>" => Some(PostOpAttr::LeakyRelu {
                negative_slope: slope.unwrap_or(0.01),
            }),
            "#IE.PRelu<>" => Some(PostOpAttr::PRelu),
            "#IE.Tanh<>" => Some(PostOpAttr::Tanh),
            "#IE.Sigmoid<>" => Some(PostOpAttr::Sigmoid),
            "#IE.Swish<>" => Some(PostOpAttr::Swish {
                beta: beta.unwrap_or(1.0),
            }),
            "#IE.Gelu<>" => Some(PostOpAttr::Gelu),
            "#IE.Exp<>" => Some(PostOpAttr::Exp),
            "#IE.HSwish<>" => Some(PostOpAttr::HSwish),
            _ => None,
        }
    }
}

pub fn is(ctx: &IrContext, op: OpId, name: &OpName) -> bool {
    &ctx.op(op).name == name
}

/// utils/locations.hpp `appendLoc(loc, suffix)` — the pass-created ops
/// carry `<orig>.suffix` locations (part of emitted names, kept).
pub fn append_loc(ctx: &IrContext, op: OpId, suffix: &str) -> String {
    let base = ctx.op(op).loc.clone().unwrap_or_default();
    if base.is_empty() {
        suffix.to_string()
    } else {
        format!("{base}.{suffix}")
    }
}

// ---- IE.MatMulOp (IE/ops/arithmetic.td def IE_MatMulOp): operands
// input1/input2, results output, attrs transpose_a/transpose_b (Bool). ----

pub fn matmul_transpose_a(ctx: &IrContext, op: OpId) -> bool {
    ctx.get_attr(op, "transpose_a")
        .and_then(|a| match a {
            Attribute::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(false)
}

pub fn matmul_transpose_b(ctx: &IrContext, op: OpId) -> bool {
    ctx.get_attr(op, "transpose_b")
        .and_then(|a| match a {
            Attribute::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(false)
}

/// cloneMatMulOp (dialect/IE/utils/matmul.hpp:16-57): clone + set the new
/// operands (+ optional transpose flag overrides), then
/// `vpux::inferReturnTypes(newOp, ALL)` — the result type is RE-INFERRED
/// from the new operands ([`matmul_result_shape`]), never the original's.
pub fn clone_matmul(
    rw: &mut PatternRewriter,
    orig: OpId,
    input1: ValueId,
    input2: ValueId,
    transpose_a: Option<bool>,
    transpose_b: Option<bool>,
) -> OpId {
    let (ta, tb) = (
        transpose_a.unwrap_or_else(|| matmul_transpose_a(rw.ctx, orig)),
        transpose_b.unwrap_or_else(|| matmul_transpose_b(rw.ctx, orig)),
    );
    let s1 = rw.ctx.value(input1).ty.shape.raw().to_vec();
    let s2 = rw.ctx.value(input2).ty.shape.raw().to_vec();
    let out_shape = matmul_result_shape(&s1, &s2, ta, tb);
    let elem = rw.ctx.value(input1).ty.elem_type;
    let out_ty = retyped(out_shape, elem);
    let new = rw.create_before(orig, MATMUL(), vec![input1, input2], vec![out_ty]);
    for (k, v) in rw.ctx.op(orig).attrs.clone() {
        rw.ctx.set_attr(new, &k, v);
    }
    // mlir::Operation::clone keeps the original's loc (utils/matmul.hpp:
    // 19-25 details::cloneMatMulOp clones the op wholesale); callers that
    // need a different loc override it afterwards (e.g. takeOpLoc
    // slice_{0} in matmul_inputs_to_2d.cpp:541)
    // mlir::Operation::clone keeps the original's loc (utils/matmul.hpp:
    // 19-25 details::cloneMatMulOp clones the op wholesale); callers that
    // need a different loc override it afterwards (e.g. takeOpLoc
    // slice_{0} in matmul_inputs_to_2d.cpp:541)
    rw.ctx.op_mut(new).loc = rw.ctx.op(orig).loc.clone();
    if let Some(ta) = transpose_a {
        rw.ctx.set_attr(new, "transpose_a", Attribute::Bool(ta));
    }
    if let Some(tb) = transpose_b {
        rw.ctx.set_attr(new, "transpose_b", Attribute::Bool(tb));
    }
    new
}

/// IE::MatMulOp::inferReturnTypeComponents (dialect/IE/IR/ops/matmul.cpp:
/// 17-24 doc rules): 1D operands lift ([K]→[1,K] as lhs, [K]→[K,1] as
/// rhs); the transpose flags swap each operand's H/W; ranks align by
/// left-1-padding; batch dims broadcast elementwise; output = batch ++
/// [M, N]. The 1D squeeze-backs (vector-matrix drops the M axis,
/// matrix-vector drops N, [M]x[M]→[1]) follow the same doc.
// ---------------------------------------------------------------------------
// IE/utils/matmul.cpp — the grouped-matmul cost model (MILE-12: the
// enable-grouped-matmul TRUE flip needs it; dump-first pinned on the
// DeepSeek genai walk — the 56 shrunk GQA matmuls hit BOTH call sites).
// ---------------------------------------------------------------------------

/// The NPU4000 DefaultHW resources (the module config the reference
/// compile carries — pinned from the reference's own module dump,
/// probe-ds12-dumpstats-b: `config.Resources 1 of @NCE` with
/// `MemoryResource 1571840 bytes of @CMX_NN` and the ReservedMemory
/// modules 16+512+1024+512+82944+15360; `ExecutorResource 1 of @DPU`).
pub const NPU4000_TOTAL_CMX_BYTES: i64 = 1571840 - (16 + 512 + 1024 + 512 + 82944 + 15360);
/// getTileExecutor(module)->getCount() — the NCE tile count (1 on the
/// NPU4000 DefaultHW dump).
pub const NPU4000_TILE_COUNT: i64 = 1;

/// VPU::NCEInvariant::VPU_CHANNEL_ALIGNMENT (VPUIP/interfaces/
/// nce_invariant.hpp) + NCEInvariant::getAlignment (float types -> 16).
const VPU_CHANNEL_ALIGNMENT: i64 = 16;
/// VPU::NCEInvariant::VPU_DIMENSION_LIMIT.
const VPU_DIMENSION_LIMIT: i64 = 8192;
/// VPUIP::NCEInvariant::WEIGHT_TABLE_NUM_ELEMENTS_PER_OC (:26).
const WEIGHT_TABLE_NUM_ELEMENTS_PER_OC: i64 = 4;
/// arch37xx::DPU_MAX_KERNEL_SIZE = 11 (NPU37XX/dialect/config/
/// constraints.hpp:20 — NPU40XX's initializer reuses it,
/// NPU40XX/dialect/config/constraints_initializer.cpp:26).
const DPU_MAX_KERNEL_SIZE: i64 = 11;

/// predictElemTypeSizeInBits (IE/utils/matmul.cpp:26-33): float types
/// count as FP16 (the ConvertPrecisionToFP assumption).
fn predict_elem_type_size_in_bits(elem: ElemType) -> i64 {
    match elem {
        ElemType::F32 | ElemType::F64 | ElemType::F16 | ElemType::BF16 => 16,
        _ => (elem.bit_width() as i64).max(1),
    }
}

/// The 3D matmul shapes ([B, H, IC] / [B, IC, OC]) — strip the leading
/// dim of a rank>3 shape, folding it into B (matmul.cpp:175-182).
fn to_3d(shape: &[i64]) -> Vec<i64> {
    if shape.len() > 3 {
        let mut s = shape[1..].to_vec();
        s[0] *= shape[0];
        s
    } else {
        shape.to_vec()
    }
}

/// getExpandedCMXUsagePerGroup (IE/utils/matmul.cpp:36-82): the
/// post-expand-activation-channels CMX estimate per group.
fn get_expanded_cmx_usage_per_group(
    ctx: &IrContext,
    op: OpId,
    input1_3d: &[i64],
    input2_3d: &[i64],
) -> i64 {
    let ta = matmul_transpose_a(ctx, op);
    let tb = matmul_transpose_b(ctx, op);
    // Dims3D::Act = B(0), H(1), IC(2); Filter = B(0), IC(1), OC(2)
    let sizeof_ic = input1_3d[if ta { 1 } else { 2 }];
    let sizeof_oc = input2_3d[if tb { 1 } else { 2 }];
    let input1_elem = ctx.value(ctx.op(op).operands[0]).ty.elem_type;
    let output_elem = ctx.value(ctx.op(op).results[0]).ty.elem_type;
    let input2_elem = ctx.value(ctx.op(op).operands[1]).ty.elem_type;
    let size_of_ice =
        (sizeof_ic + VPU_CHANNEL_ALIGNMENT - 1) / VPU_CHANNEL_ALIGNMENT * VPU_CHANNEL_ALIGNMENT;
    let total1: i64 = input1_3d.iter().product();
    let input1_size_bits = total1 * predict_elem_type_size_in_bits(input1_elem) * size_of_ice
        / sizeof_ic
        / input1_3d[0];
    let input1_size_bytes = input1_size_bits / 8;
    let size_of_oce =
        (sizeof_oc + VPU_CHANNEL_ALIGNMENT - 1) / VPU_CHANNEL_ALIGNMENT * VPU_CHANNEL_ALIGNMENT;
    let input2_size_bits = size_of_ice * size_of_oce * predict_elem_type_size_in_bits(input2_elem);
    let input2_size_bytes = input2_size_bits / 8;
    let size_h = if ta { input1_3d[2] } else { input1_3d[1] };
    let output_size_bits = size_h * size_of_oce * predict_elem_type_size_in_bits(output_elem);
    let output_size_bytes = output_size_bits / 8;
    let weight_table_size_bytes = size_of_oce * WEIGHT_TABLE_NUM_ELEMENTS_PER_OC * 4;
    input1_size_bytes + input2_size_bytes + output_size_bytes + weight_table_size_bytes
}

/// isGroupBiggerThanTileCount (IE/utils/matmul.cpp:84-93) — E-153097: a
/// batch equal to the tile count at least fits CMX.
fn is_group_bigger_than_tile_count(input_shape: &[i64]) -> bool {
    let num_of_tiles = NPU4000_TILE_COUNT;
    let batch_size = if input_shape.len() == 3 {
        input_shape[0]
    } else {
        input_shape[1] * input_shape[0]
    };
    if num_of_tiles == 3 {
        batch_size > num_of_tiles
    } else {
        batch_size >= num_of_tiles
    }
}

/// isMatmulSoftmaxMatmulAndNotAligned (IE/utils/matmul.cpp:95-143): a
/// Matmul<-Softmax<-Matmul sandwich whose concat-of-matmuls producer is
/// misaligned with a small batch (the unroll-preference arm).
fn is_matmul_softmax_matmul_and_not_aligned(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    // :99-105 — a softmax producer on either input
    let mut softmax = None;
    for &inp in &[od.operands[0], od.operands[1]] {
        if let Some(def) = ctx.defining_op(inp) {
            if ctx.op(def).name == OpName::new("IE", "SoftMax") {
                softmax = Some(def);
                break;
            }
        }
    }
    let Some(softmax) = softmax else {
        return false;
    };
    // :107-118 — walk the softmax input's view-like single-use producers
    // to a Concat
    let mut producer = ctx.defining_op(ctx.op(softmax).operands[0]);
    let mut concat = None;
    while let Some(p) = producer {
        let n = ctx.op(p).name.to_string();
        let is_view_like = n.starts_with("IE.Reshape")
            || n.starts_with("IE.AffineReshape")
            || n.starts_with("IE.ShapeCast")
            || n.starts_with("IE.Transpose")
            || n.starts_with("IE.PermuteCast")
            || n.starts_with("IE.View")
            || n.starts_with("IE.squeeze")
            || n.starts_with("IE.Unsqueeze");
        if !is_view_like
            || ctx.op(p).results.is_empty()
            || ctx.value(ctx.op(p).results[0]).uses.len() != 1
        {
            break;
        }
        let next = ctx
            .op(p)
            .operands
            .first()
            .copied()
            .and_then(|v| ctx.defining_op(v));
        if let Some(n) = next {
            if ctx.op(n).name == OpName::new("IE", "Concat") {
                concat = Some(n);
                break;
            }
        }
        producer = next;
    }
    let Some(concat) = concat else {
        return false;
    };
    // :123-126 — all the concat's inputs are matmuls
    let all_inputs_are_matmul = ctx.op(concat).operands.iter().all(|&v| {
        ctx.defining_op(v)
            .map(|d| ctx.op(d).name == MATMUL())
            .unwrap_or(false)
    });
    // :128-136 — the channel alignment check
    let input2 = od.operands[1];
    let input2_dims = ctx.value(input2).ty.shape.raw().to_vec();
    let input2_rank = input2_dims.len();
    let input_channel_dim = input2_dims[if tb_idx(ctx, op) {
        input2_rank - 1
    } else {
        input2_rank - 2
    }];
    let output_channel_dim = input2_dims[if tb_idx(ctx, op) {
        input2_rank - 2
    } else {
        input2_rank - 1
    }];
    let is_aligned = input_channel_dim % VPU_CHANNEL_ALIGNMENT == 0
        && output_channel_dim % VPU_CHANNEL_ALIGNMENT == 0;
    // :138-140 — small batch + misaligned + concat-of-matmuls
    const BATCH_SIZE_TO_UNROLL: i64 = 10;
    !is_aligned && input2_dims[input2_rank - 3] < BATCH_SIZE_TO_UNROLL && all_inputs_are_matmul
}

fn tb_idx(ctx: &IrContext, op: OpId) -> bool {
    matmul_transpose_b(ctx, op)
}

/// isGroupedMatMulBeneficial (IE/utils/matmul.cpp:169-215) — "does single
/// group (2D MatMul) fit into CMX" + the small-output and tile-count
/// preferences.
pub fn is_grouped_matmul_beneficial(
    ctx: &IrContext,
    op: OpId,
    input1_shape: &[i64],
    input2_shape: &[i64],
) -> bool {
    let input1_3d = to_3d(input1_shape);
    let input2_3d = to_3d(input2_shape);
    let expanded_cmx_usage_per_group =
        get_expanded_cmx_usage_per_group(ctx, op, &input1_3d, &input2_3d);
    if is_matmul_softmax_matmul_and_not_aligned(ctx, op) {
        return false;
    }
    // EnsureNCEOpsSizeRequirements: IC out of the NCE dimension limit
    if input1_3d[2] > VPU_DIMENSION_LIMIT {
        return false;
    }
    // NCEMatMulOp requires the same G on both sides
    if input1_3d[0] != input2_3d[0] {
        return false;
    }
    // avoid expensive spills when the per-group output is large (#E154850)
    let out_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    let output_size: i64 = out_shape.iter().product::<i64>() * 2; // float16Size
    const PER_GROUP_OUTPUT_SIZE_LIMIT: i64 = 200_000;
    let small_output_size = output_size / input1_3d[0] < PER_GROUP_OUTPUT_SIZE_LIMIT;
    let safety_factor = 0.9;
    let fit_into_cmx = input1_3d[0] == 1
        || (expanded_cmx_usage_per_group as f64) < NPU4000_TOTAL_CMX_BYTES as f64 * safety_factor;
    let group_bigger_than_tiles = is_group_bigger_than_tile_count(input1_shape);
    fit_into_cmx && small_output_size && group_bigger_than_tiles
}

/// isGroupedMatMulBeneficialToGroupConv (IE/utils/matmul.cpp:145-167).
pub fn is_grouped_matmul_beneficial_to_group_conv(
    ctx: &IrContext,
    op: OpId,
    input1_shape: &[i64],
    input2_shape: &[i64],
) -> bool {
    let input1_3d = to_3d(input1_shape);
    let input2_3d = to_3d(input2_shape);
    let tb = matmul_transpose_b(ctx, op);
    let input_channel = if tb { input2_3d[1] } else { input2_3d[2] };
    let output_channel = if tb { input2_3d[2] } else { input2_3d[1] };
    input1_3d[0] >= VPU_CHANNEL_ALIGNMENT
        && input2_3d[0] >= VPU_CHANNEL_ALIGNMENT
        && input_channel <= DPU_MAX_KERNEL_SIZE
        && output_channel == 1
}

pub fn matmul_result_shape(s1: &[i64], s2: &[i64], ta: bool, tb: bool) -> Vec<i64> {
    let a_was_1d = s1.len() == 1;
    let b_was_1d = s2.len() == 1;
    let mut a = if a_was_1d {
        vec![1, s1[0]]
    } else {
        s1.to_vec()
    };
    let mut b = if b_was_1d {
        vec![s2[0], 1]
    } else {
        s2.to_vec()
    };
    let m = if ta { a[a.len() - 1] } else { a[a.len() - 2] };
    let n = if tb { b[b.len() - 2] } else { b[b.len() - 1] };
    while a.len() < b.len() {
        a.insert(0, 1);
    }
    while b.len() < a.len() {
        b.insert(0, 1);
    }
    let mut out: Vec<i64> = a[..a.len() - 2]
        .iter()
        .zip(b[..b.len() - 2].iter())
        .map(|(&x, &y)| x.max(y))
        .collect();
    out.push(m);
    out.push(n);
    // the 1D squeeze-backs
    if a_was_1d && !b_was_1d {
        let mpos = out.len() - 2;
        out.remove(mpos);
    } else if b_was_1d && !a_was_1d {
        out.pop();
    } else if a_was_1d && b_was_1d {
        out = vec![1];
    }
    out
}

// ---- IE.SoftMaxOp (activation.td): attr axis (I64). ----

pub fn softmax_axis(ctx: &IrContext, op: OpId) -> i64 {
    // SoftMaxOp::getAxisIndAttr — the .td pretty spelling `axisInd`;
    // the substrate builder form uses `axis` (checked first)
    for key in ["axis", "axisInd"] {
        if let Some(a) = ctx.get_attr(op, key) {
            if let Some(v) = a.as_int() {
                return v;
            }
            if let Attribute::Opaque(text) = a {
                if let Some(num) = text.trim().strip_suffix(": i64") {
                    if let Ok(v) = num.trim().parse::<i64>() {
                        return v;
                    }
                }
            }
        }
    }
    -1
}

// ---- IE.ReshapeOp (shape_manipulation.td): operand input + the
// folded `shape` IntArray attr; the shape_value operand form is the
// dynamic case (not exercised by the static corpus). ----

/// builder.createOrFold<IE::ReshapeOp>(loc, input, shape_attr) — the
/// fold path (constant input) belongs to the canonicalizer's const
// dialect folding (recorded wave-5 gap); create is the non-fold
/// behavior, which is what the corpus paths take.
pub fn create_reshape(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    shape: Vec<i64>,
) -> ValueId {
    let elem = rw.ctx.value(input).ty.elem_type;
    let rank = shape.len();
    let ty = NdType::new(
        Shape(shape.clone()),
        DimsOrder::from_num_dims(rank),
        elem,
        MemoryKind::DDR,
    );
    let op = rw.create_before(anchor, RESHAPE(), vec![input], vec![ty]);
    rw.ctx.set_attr(op, "shape", Attribute::IntArray(shape));
    rw.ctx.op(op).results[0]
}

/// IE::TransposeOp::create(builder, loc, input, /*shape_value=*/nullptr,
/// orderAttr) — the order rides as the `order` permutation IntArray
/// (mlir::AffineMapAttr permutation on this substrate).
pub fn create_transpose(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    perm: Vec<i64>,
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    // permuted shape: out[i] = in[perm[i]]
    let out_shape: Vec<i64> = perm
        .iter()
        .map(|&p| in_ty.shape.raw()[p as usize])
        .collect();
    let rank = out_shape.len();
    let mut ty = NdType::new(
        Shape(out_shape),
        DimsOrder::from_num_dims(rank),
        in_ty.elem_type,
        MemoryKind::DDR,
    );
    // the transpose preserves the element type INCLUDING its quant
    // decoration (the quantized-output swap chains through it)
    ty.quant = in_ty.quant.clone();
    let op = rw.create_before(anchor, TRANSPOSE(), vec![input], vec![ty]);
    rw.ctx.set_attr(op, "order", Attribute::IntArray(perm));
    rw.ctx.op(op).results[0]
}

/// IE::SwishOp::create(rewriter, loc, input, /*beta_value=*/nullptr,
/// /*beta_attr=*/nullptr) — null beta = the 1.0 default spelled in the
/// printed form (swish_fusion.mlir: beta_value = 1.000000e+00 : f64).
pub fn create_swish(rw: &mut PatternRewriter, anchor: OpId, input: ValueId) -> ValueId {
    let ty = rw.ctx.value(input).ty.clone();
    let op = rw.create_before(anchor, SWISH(), vec![input], vec![ty]);
    // swish_fusion.cpp:90 — the Swish keeps the Multiply's location.
    let loc = rw.ctx.op(anchor).loc.clone();
    rw.ctx.op_mut(op).loc = loc;
    rw.ctx.set_attr(
        op,
        "beta_value",
        Attribute::Opaque("1.000000e+00 : f64".to_string()),
    );
    rw.ctx.op(op).results[0]
}

/// The NdType with `shape` and the rank-canonical order (the substrate
/// form of NDTypeInterface::changeShape + DimsOrder::fromNumDims).
pub fn retyped(shape: Vec<i64>, elem: ElemType) -> NdType {
    let rank = shape.len();
    NdType::new(
        Shape(shape),
        DimsOrder::from_num_dims(rank),
        elem,
        MemoryKind::DDR,
    )
}

// ---------------------------------------------------------------------------
// createOrFold — the builder-with-fold path the reference passes invoke
// (`builder.createOrFold<IE::ReshapeOp>` / `<IE::ConvertOp>`). The fold
// semantics are part of the observable IR (identity reshapes vanish,
// constant inputs fold into new const.Declare ops), transcribed from
// IE::ReshapeOp::fold (dialect/IE/IR/ops/reshape.cpp:123-137) and
// IE::ConvertOp::fold (dialect/IE/IR/ops/convert.cpp:59-68).
// ---------------------------------------------------------------------------

/// Is `value` the result of a `const.Declare` (the Const::ContentAttr
/// operand of the fold)?
fn const_declare_result(ctx: &IrContext, value: ValueId) -> Option<OpId> {
    let def = ctx.defining_op(value)?;
    if ctx.op(def).name == OpName::new("const", "Declare") {
        Some(def)
    } else {
        None
    }
}

/// builder.createOrFold<IE::ReshapeOp>(loc, input, shapeAttr) — the
/// non-dynamic form (`createReshape`, convert_shape_to_4d.cpp:481-490).
/// reshape.cpp:125-127: identity reshapes fold to the input;
/// :129-132: constant inputs fold into a reshaped const.Declare
/// (ContentAttr.transform().reshape — a metadata transform, the content
/// bytes ride along unchanged).
pub fn create_or_fold_reshape(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    loc: &str,
    input: ValueId,
    shape: Vec<i64>,
) -> ValueId {
    let in_ty = ctx.value(input).ty.clone();
    let out_ty = retyped(shape.clone(), in_ty.elem_type);
    // reshape.cpp:125-127 — the identity fold compares the input type
    // against the RESHAPE OP's inferred type (reshape.cpp:95-115:
    // DimsOrder::fromNumDims). A const whose order differs from the
    // canonical rank order FAILS this check on the order alone and
    // takes the const fold below even at an unchanged shape — the
    // reference's own ReorderedConstBroadCastOnOneDim output pins it
    // (a #const.Reshape<[same shape]> appended to a same-shaped const).
    if in_ty == out_ty {
        return input;
    }
    if let Some(decl) = const_declare_result(ctx, input) {
        // reshape.cpp:129-132 — the folded const takes the CONTENT's
        // type (const/attributes/reshape.cpp inferOutputType:
        // changeShape on the content type — the source const's ORDER
        // and elem with the new shape), NOT the op's fromNumDims type;
        // the ContentAttr print keeps base content + the appended
        // #const.Reshape transform (the substrate's window semantics
        // ride content_bytes unchanged, base+transforms on the lit
        // attrs — stamp_const_transform).
        let mut content_ty = in_ty.clone();
        content_ty.shape = Shape(shape.clone());
        // a rank change cannot keep the input's order (a 4-D order on a
        // 2-D type is invalid) — fromNumDims, the op-form order
        if shape.len() != in_ty.shape.rank() {
            content_ty.order = DimsOrder::from_num_dims(shape.len());
        }
        let new = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("const", "Declare"),
            vec![],
            vec![content_ty.clone()],
            Some(loc.to_string()),
            pos,
        );
        let payload = ctx
            .op(decl)
            .attrs
            .get("content_bytes")
            .cloned()
            .or_else(|| ctx.op(decl).attrs.get("content").cloned());
        if let Some(c) = payload {
            ctx.set_attr(new, "content", c.clone());
            ctx.set_attr(new, "content_bytes", c);
        }
        // the folded const keeps the source-element storage (the
        // CastElemType moveBuffer model — see create_or_fold_convert)
        if let Some(a) = ctx.op(decl).attrs.get("storage_elem").cloned() {
            ctx.set_attr(new, "storage_elem", a);
        }
        // ...and the :549 dequantize stamp rides the same window (see
        // propagate_storage_elem)
        if let Some(a) = ctx.op(decl).attrs.get("const_dequantize").cloned() {
            ctx.set_attr(new, "const_dequantize", a);
        }
        if let Some(a) = ctx.op(decl).attrs.get("const_dequantize_shape").cloned() {
            ctx.set_attr(new, "const_dequantize_shape", a);
        }
        // the base window's splat count survives a reshape unchanged
        if let Some(a) = ctx.op(decl).attrs.get("lit_splat_count").cloned() {
            ctx.set_attr(new, "lit_splat_count", a);
        }
        let shape_text = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        crate::vpux::passes::canonicalizer::stamp_const_transform(
            ctx,
            new,
            decl,
            format!("#const.Reshape<[{shape_text}]>"),
        );
        // The fold product's CSE identity is the base const's identity
        // + the transform (the reference's ContentAttr: base content
        // + the appended transform — GreedyPatternRewriteDriver.cpp:
        // 529-531 materializes the folded attr; the folder's
        // uniquedConstants key is the ATTR, so resource-backed bases
        // never merge on equal bytes alone). Without the derived key
        // the product's `content` rides as materialized Bytes and the
        // bytes-hash regime merges two createOrFold products of
        // DIFFERENT import consts whose values happen to be equal (the
        // LLM's Select zero-bound vs the FQ in_low class).
        {
            let tok = ctx.type_token(&content_ty);
            let key = crate::vpux::passes::canonicalizer::derived_content_attr(
                ctx,
                decl,
                format!("reshape::t{tok}"),
            );
            ctx.set_attr(new, "content_attr", key);
        }
        return ctx.op(new).results[0];
    }
    let shape_attr = out_ty.shape.raw().to_vec();
    let op = crate::vpux::ir::create_op_at(
        ctx,
        RESHAPE(),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(
        op,
        "shape",
        crate::vpux::ir::Attribute::IntArray(shape_attr),
    );
    ctx.op(op).results[0]
}

/// builder.createOrFold<IE::ConvertOp>(loc, input, dstElemType) — the
/// materializer `setupConvertPrecision` installs
/// (IE/utils/convert_op_types.cpp:171-185).
/// convert.cpp:63-65 (ConvertOp::fold): constant inputs fold into a
/// casted const.Declare carrying `attr.transform().castElemType(dst)`.
/// GQA2 RECONCILE: the reference's CastElemTypeAttr::transform is
/// `Content::moveBuffer` (cast_elem_type.cpp:34-38) — the cast
/// RE-TYPES the buffer, the bytes stay the SOURCE element's storage,
/// and every reader converts on the fly (`Content::getValues<T>`
/// dispatches over getStorageElemType, const/utils/content.hpp:198).
/// The substrate mirrors this: the float casts keep the byte window
/// and stamp `storage_elem` (the readers — the bias table read at the
/// source precision, the sparsify/blob reads at the final type —
/// materialize through ie::const_bytes_at_type); the i64 -> i32 pair
/// stays the eager low-word re-window (the integer cast IS the value
/// conversion there — the zdec index consts' own form).
pub fn create_or_fold_convert(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    loc: &str,
    input: ValueId,
    dst_elem: ElemType,
) -> ValueId {
    let in_ty = ctx.value(input).ty.clone();
    let out_ty = NdType::new(in_ty.shape.clone(), in_ty.order, dst_elem, in_ty.mem_kind);
    if let Some(decl) = const_declare_result(ctx, input) {
        let content = ctx.op(decl).attrs.get("content").cloned();
        let content_bytes = ctx.op(decl).attrs.get("content_bytes").cloned();
        // the baked byte cast (see the doc comment above): i64 -> i32
        // re-windows each 8-byte LE element to its 4-byte LE low word
        let cast_bytes = |b: &[u8]| -> Vec<u8> {
            if in_ty.elem_type == ElemType::I64 && dst_elem == ElemType::I32 {
                b.chunks_exact(8)
                    .flat_map(|w| w[..4].to_vec())
                    .collect::<Vec<u8>>()
            } else {
                b.to_vec()
            }
        };
        let new = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("const", "Declare"),
            vec![],
            vec![out_ty.clone()],
            Some(loc.to_string()),
            pos,
        );
        if let Some(c) = content {
            let c = c
                .as_byte_arc()
                .map(|b| crate::vpux::ir::Attribute::Bytes(cast_bytes(&b).into()))
                .unwrap_or(c);
            ctx.set_attr(new, "content", c);
        }
        if let Some(cb) = content_bytes {
            let cb = cb
                .as_byte_arc()
                .map(|b| crate::vpux::ir::Attribute::Bytes(cast_bytes(&b).into()))
                .unwrap_or(cb);
            ctx.set_attr(new, "content_bytes", cb);
        }
        // CastElemTypeAttr::transform = Content::moveBuffer
        // (cast_elem_type.cpp:34-38): a float cast RE-TYPES the buffer —
        // the bytes stay the SOURCE element's storage and the readers
        // convert on the fly (getValues<T> over getStorageElemType,
        // const/utils/content.hpp:198-213). Record the source element
        // (the i64->i32 arm above is the eager integer form — its low-
        // word re-window IS the value conversion — and needs no
        // storage).
        // GQA8 RECONCILE: the INTEGER -> FLOAT casts are moveBuffer too
        // (the reference's Greater const: the i64 [0,1,2,3] folds to an
        // F16-typed const whose band slot materializes as 8 B of f16 —
        // getValues<f16> over the i64 storage; the golden's band @0xc0
        // = 00 00 00 3c 00 40 00 42). Without the storage marker the
        // 32 B of i64 bytes rode under the F16 type unconverted.
        // QWEN R12 (the q/k/v Add-const class): moveBuffer keeps the
        // storage for EVERY float cast — the earlier >16-bit guard let
        // the EQUAL-WIDTH bf16->f16 casts through unstamped, so the
        // raw bf16 bits rode under the F16 type all the way to the ELF
        // (the golden holds the CONVERTED f16 bytes — placement-proven
        // round 12). Float->float != identity stamps the storage;
        // materialize_elem_bytes covers the width classes.
        // AND the DEEPEST STORAGE WINS: a folded cast over an ALREADY
        // STAMPED const keeps the source const's storage (Content's
        // _storageElemType never changes under moveBuffer chains —
        // the bf16 ->f32 fold stamps bf16, the f32->f16 fold over it
        // must KEEP bf16, not re-stamp F32: the re-stamp made the
        // stamp inconsistent with the byte window and the expand
        // fold's MILE-18 validation dropped it, sending the raw bf16
        // bits to the ELF).
        let is_int_to_float = in_ty.elem_type.is_integer() && dst_elem.is_float();
        if in_ty.elem_type != dst_elem
            && ((in_ty.elem_type.is_float() && dst_elem.is_float()) || is_int_to_float)
        {
            let deepest = ctx.get_attr(decl, "storage_elem").cloned().unwrap_or(
                crate::vpux::ir::Attribute::Str(in_ty.elem_type.name().to_string()),
            );
            ctx.set_attr(new, "storage_elem", deepest);
        }
        // the :549 dequantize stamp rides the window through the cast
        // (see propagate_storage_elem)
        if let Some(a) = ctx.op(decl).attrs.get("const_dequantize").cloned() {
            ctx.set_attr(new, "const_dequantize", a);
        }
        if let Some(a) = ctx.op(decl).attrs.get("const_dequantize_shape").cloned() {
            ctx.set_attr(new, "const_dequantize_shape", a);
        }
        // The fold product's CSE identity: the base const's identity +
        // the transform (create_or_fold_reshape's comment — the same
        // ContentAttr-model fix; without it the product's materialized
        // Bytes content collides two products of different import
        // consts with equal values).
        {
            let tok = ctx.type_token(&out_ty);
            let key = crate::vpux::passes::canonicalizer::derived_content_attr(
                ctx,
                decl,
                format!("convert::t{tok}"),
            );
            ctx.set_attr(new, "content_attr", key);
        }
        return ctx.op(new).results[0];
    }
    let op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "Convert"),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(
        op,
        "dst_elem_type",
        crate::vpux::ir::Attribute::Str(dst_elem.name().to_string()),
    );
    ctx.op(op).results[0]
}

// --- the folded-cast storage model -------------------------------------------
//
// `Const::CastElemTypeAttr::transform` is `Content::moveBuffer`
// (cast_elem_type.cpp:34-38): the cast RE-TYPES the buffer — the bytes
// stay the SOURCE element's storage, and every reader converts on the
// fly (`Content::getValues<T>`, const/utils/content.hpp:174-213 —
// "convert element type on the fly", dispatched over
// `getStorageElemType()`). A folded float cast therefore keeps the
// source bytes: the bias reader (`getValues<float>` over an f32
// storage, nce_sparsity.cpp:43+88) reads the FULL source precision,
// while the sparsify/blob readers (`getValues<f16>` — the content's
// FINAL type) get the converted values.
//
// The substrate records the source element as the `storage_elem` attr
// on the re-typed const; the readers materialize through
// `materialize_elem_bytes`.

/// The folded const's storage element (the pre-cast element the bytes
/// are actually stored in) — None when the bytes match the type.
pub fn storage_elem_of(ctx: &IrContext, op: OpId) -> Option<ElemType> {
    let name = ctx.get_attr(op, "storage_elem").and_then(|a| a.as_str())?;
    ElemType::from_name(name)
}

/// A const.Declare's payload byte window — the substrate's dual attr
/// spelling: pass-materialized consts carry Bytes under BOTH
/// "content_bytes" and "content"; IMPORTED consts carry the Opaque
/// print form under "content" with the Bytes window under
/// "content_bytes" (the reshape.cpp:129-132 convention, ie.rs:604-609).
/// Readers that need the actual bytes (the KG table builder, the
/// align paths, the bias folds) must go through here.
pub fn const_payload_bytes(ctx: &IrContext, op: OpId) -> Option<Vec<u8>> {
    let od = ctx.op(op);
    if od.name != OpName::new("const", "Declare") {
        return None;
    }
    match od
        .attrs
        .get("content_bytes")
        .or_else(|| od.attrs.get("content"))
    {
        Some(a) => a.as_byte_slice().map(|b| b.to_vec()),
        _ => None,
    }
}

/// `Content::getValues<T>` — convert the storage bytes to the
/// destination element (the on-the-fly conversion over
/// getStorageElemType). F32→F16 is the golden mnist's own path (the
/// compressed weights band); the identity and the widenings cover the
/// remaining corpus forms.
pub fn materialize_elem_bytes(bytes: &[u8], from: ElemType, to: ElemType) -> Vec<u8> {
    if from == to {
        return bytes.to_vec();
    }
    match (from, to) {
        (ElemType::F32, ElemType::F16) => bytes
            .chunks_exact(4)
            .flat_map(|w| {
                let v = f32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(v).to_le_bytes()
            })
            .collect(),
        (ElemType::F16, ElemType::F32) => bytes
            .chunks_exact(2)
            .flat_map(|w| {
                let h = u16::from_le_bytes([w[0], w[1]]);
                f16_bits_to_f32_pub(h).to_le_bytes()
            })
            .collect(),
        // QWEN R12 (the q/k/v Add-const class): getValues<f16> over a
        // BF16 storage — the folded Convert's moveBuffer keeps the
        // bf16 bytes (cast_elem_type.cpp:34-38), and the blob-side
        // read converts through f32 (bf16 = the top half, exact; then
        // the shared f32->f16 RN converter). The widening read mirrors
        // it exactly.
        (ElemType::BF16, ElemType::F16) => bytes
            .chunks_exact(2)
            .flat_map(|w| {
                let bits = u16::from_le_bytes([w[0], w[1]]) as u32;
                let v = f32::from_bits(bits << 16);
                crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(v).to_le_bytes()
            })
            .collect(),
        (ElemType::BF16, ElemType::F32) => bytes
            .chunks_exact(2)
            .flat_map(|w| {
                let bits = u16::from_le_bytes([w[0], w[1]]) as u32;
                f32::from_bits(bits << 16).to_le_bytes()
            })
            .collect(),
        // GQA8 RECONCILE: the int->float read (getValues<f16> over an
        // i64 storage — the folded Greater const's own form; the golden
        // band slot = 8 B of f16 [0,1,2,3])
        (ElemType::I64, ElemType::F16) => bytes
            .chunks_exact(8)
            .flat_map(|w| {
                let v = i64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
                crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(v as f32)
                    .to_le_bytes()
            })
            .collect(),
        // MILE-29 (the LLM blob emission): getValues<f16> over a U8
        // storage — the sparsified-weights KG tables' u8 payload read
        // as f16 (each byte widened)
        (ElemType::U8, ElemType::F16) => bytes
            .iter()
            .flat_map(|&b| {
                crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(b as f32)
                    .to_le_bytes()
            })
            .collect(),
        (ElemType::U8, ElemType::F32) => bytes
            .iter()
            .flat_map(|&b| (b as f32).to_le_bytes())
            .collect(),
        _ => unimplemented!("Content::getValues conversion {from:?} -> {to:?} not translated"),
    }
}

/// f16 bits -> f32 (the widening half of the on-the-fly conversion).
pub fn f16_bits_to_f32_pub(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match exp {
        0 => {
            if frac == 0 {
                sign << 31
            } else {
                let mut e: i32 = -1;
                let mut f = frac as i32;
                while f & 0x400 == 0 {
                    f <<= 1;
                    e -= 1;
                }
                f &= 0x3ff;
                (sign << 31) | (((127 - 15 + 1 + e) as u32) << 23) | ((f as u32) << 13)
            }
        }
        0x1f => (sign << 31) | (0xff << 23) | (frac << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

/// Propagate the folded-cast storage elem from one const to its fold
/// product (every const fold that carries the content window over must
/// keep the storage — the reference's transforms all operate on
/// `getStorageElemType()` buffers).
///
/// MILE-55 (round 9): the `const_dequantize` stamp (the :549 symbolic
/// form's quant params) rides the same window — the reference's chain
/// keeps the quant casts composed through every transform (the FA
/// chain carries CastElemType<quant.uniform<...>> under the
/// Reshape/AffineReshape), so a fold product that keeps the raw
/// window keeps the dequantize too. Without the copy the AR/Reshape
/// folds orphaned the params and the blob-side reader fell back to
/// the plain element widening.
pub fn propagate_storage_elem(ctx: &mut IrContext, new: OpId, from: OpId) {
    if let Some(a) = ctx.op(from).attrs.get("storage_elem").cloned() {
        ctx.set_attr(new, "storage_elem", a);
    }
    if let Some(a) = ctx.op(from).attrs.get("const_dequantize").cloned() {
        ctx.set_attr(new, "const_dequantize", a);
    }
    if let Some(a) = ctx.op(from).attrs.get("const_dequantize_shape").cloned() {
        ctx.set_attr(new, "const_dequantize_shape", a);
    }
}

/// A const's content bytes materialized at its FINAL element type (the
/// `getValues<type.elem>` read — the blob-side and sparsify-side form).
///
/// MILE-55 (round 9): a const carrying the `const_dequantize` stamp
/// (the :549 symbolic form — split_fake_quant's const_dequantized)
/// materializes THROUGH the dequantize: the raw storage window
/// unpacked at the storage element, `(v - zp) * scale` per channel,
/// realized at the expressed element — the reference's own chain
/// reader (getValues over getStorageElemType + the
/// DequantizeTransformation composed in the ContentAttr). The plain
/// element widening below is NOT that read: it maps u8 232 to f16
/// 232.0 where the chain maps it to (232 - zp) * scale.
pub fn const_bytes_at_type(ctx: &IrContext, op: OpId) -> Option<Vec<u8>> {
    let bytes = ctx
        .get_attr(op, "content_bytes")
        .or_else(|| ctx.get_attr(op, "content"))?
        .as_byte_slice()?;
    let ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let to = ty.elem_type;
    if let Some(crate::vpux::ir::Attribute::Str(spelling)) = ctx.get_attr(op, "const_dequantize") {
        if let Ok(q) = crate::vpux::ir::types::parse_quantized_type(spelling) {
            let storage_elem = storage_elem_of(ctx, op).or_else(|| match q.storage() {
                crate::vpux::ir::types::QuantStorage::Elem(e) => Some(*e),
                _ => None,
            })?;
            let vals =
                crate::vpux::passes::split_fake_quant::unpack_storage_values(bytes, storage_elem)?;
            // The quant axis indexes the STAMP-TIME shape (the
            // [1,OC,1,K] form the :549 arm stamped); the reshape
            // folds preserve the linear element order, so the channel
            // is computed over that shape — the final reshaped type's
            // dim-1 names a different axis.
            let shape: Vec<i64> = ctx
                .get_attr(op, "const_dequantize_shape")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec())
                .unwrap_or_else(|| ty.shape.raw().to_vec());
            let (scales, zps, qdim) = match &q {
                crate::vpux::ir::types::QuantizedType::Uniform {
                    scale, zero_point, ..
                } => (vec![*scale], vec![*zero_point], 0usize),
                crate::vpux::ir::types::QuantizedType::UniformPerAxis {
                    scales,
                    zero_points,
                    quantized_dim,
                    ..
                } => (scales.clone(), zero_points.clone(), *quantized_dim as usize),
                _ => return None,
            };
            return Some(expand_splat_window(
                crate::vpux::passes::split_fake_quant::dequantize_values(
                    &vals, &shape, &scales, &zps, qdim, to,
                ),
                &ty,
            ));
        }
    }
    match storage_elem_of(ctx, op) {
        Some(from) if from != to => Some(expand_splat_window(
            materialize_elem_bytes(&bytes, from, to),
            &ty,
        )),
        _ => Some(expand_splat_window(bytes.to_vec(), &ty)),
    }
}

/// `Content::copyTo`'s `fillBuf` (const/utils/content.cpp:95-110): a
/// one-element window IS the splat form — the read fills
/// type.numElements() values with the single element cast to the
/// final elem (`std::fill_n(dstPtr, dst.size() / VALUE_BYTE_SIZE,
/// doCast(src.front()))` over the copyTo target, whose size is
/// `getBinarySize` = `content.getType().getTotalAllocSize()`,
/// VPUASM/ops/const_buffer.cpp:18-26). The fold products keep a splat
/// SYMBOLIC — create_const_content stamps the one-element window with
/// `lit_splat_count` riding the base metadata, and the
/// affine_reshape fold drops the count — so the expansion keys on the
/// window-vs-type arity, the reference's own splat test
/// (`src.size() == 1`). Sub-byte elements pack through
/// copySubByteContent's own fill (content.cpp:116-133) — untouched
/// here (the recorded scoping).
fn expand_splat_window(bytes: Vec<u8>, ty: &crate::vpux::ir::types::NdType) -> Vec<u8> {
    let elem = ty.elem_type;
    if elem.bit_width() < 8 {
        return bytes;
    }
    let width = (elem.bit_width() / 8) as usize;
    let count = ty.num_elements() as usize;
    if count <= 1 || bytes.len() != width {
        return bytes;
    }
    let mut out = Vec::with_capacity(count * width);
    for _ in 0..count {
        out.extend_from_slice(&bytes);
    }
    out
}

/// vpux::getValueLocation (utils/locations.cpp:28-52): the producing op's
/// location (per-result suffix for multi-result producers).
pub fn value_location(ctx: &IrContext, value: ValueId) -> String {
    match ctx.value(value).def {
        crate::vpux::ir::ValueDef::OpResult { op, index } => {
            let base = ctx.op(op).loc.clone().unwrap_or_default();
            if ctx.op(op).results.len() < 2 {
                base
            } else {
                format!("{base}.res_{index}")
            }
        }
        crate::vpux::ir::ValueDef::BlockArg { .. } => String::new(),
    }
}

/// vpux::appendLoc (utils/rewriter.cpp:440-461) on the substrate's
/// location-string form: "<base>.<suffix>".
pub fn append_loc_str(base: &str, suffix: &str) -> String {
    if base.is_empty() {
        suffix.to_string()
    } else {
        format!("{base}.{suffix}")
    }
}

/// takeOpLoc (utils/rewriter.hpp:68-75).
pub fn take_op_loc(ctx: &IrContext, op: OpId, suffix: &str) -> String {
    append_loc_str(&ctx.op(op).loc.clone().unwrap_or_default(), suffix)
}

// ---------------------------------------------------------------------------
// IE.ReorderOp (IE/ops/data_movement.td def IE_ReorderOp: operand input,
// result output, the dst_order AffineMapAttr) + the adjust-layout utils
// (dialect/IE/utils/adjust_layouts_utils.cpp:24-62).
// ---------------------------------------------------------------------------

/// The order spelling used for order-carrying attrs (dst_order /
/// mem_perm) on this substrate: the canonical name when one exists, else
/// the permutation array — the printed form differs from the reference's
/// AffineMapAttr but carries the same information (recorded judgment; the
/// byte gate arbitrates when the emit side reads it).
pub fn order_attr_str(order: &DimsOrder) -> String {
    let name = order.canonical_name();
    if !name.is_empty() {
        name.to_string()
    } else {
        format!(
            "[{}]",
            order
                .to_permutation()
                .iter()
                .map(|d| d.0.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

/// IE::ReorderOp::create(rewriter, loc, input, dstOrderAffineMap) —
/// output type = input type with the dims order changed
/// (data_movement.td: ReorderOp inferReturnTypes = changeDimsOrder).
pub fn create_reorder(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    loc: &str,
    input: ValueId,
    dst_order: DimsOrder,
) -> OpId {
    let mut out_ty = ctx.value(input).ty.clone();
    out_ty.order = dst_order;
    let op = crate::vpux::ir::create_op_at(
        ctx,
        REORDER(),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(
        op,
        "dst_order",
        Attribute::Opaque(order_attr_str(&dst_order)),
    );
    op
}

/// IE::PermuteCastOp::create(rewriter, loc, input, dstOrder, memPerm)
/// (specialized.td def IE_PermuteCastOp; result type from
/// VPU::inferPermuteReturnTypes, dialect/VPU/utils/type_infer.cpp:139-165:
/// outMemShape = applyPerm(inMemShape, memPerm); outShape =
/// outOrder.toLogicalOrder(outMemShape)). The mem_perm rides as the
/// permutation ORDER (DimsOrder::fromAffineMap of the reference's
/// AffineMapAttr) — canonical orders print their name, the rest print
/// the affine_map alias the lit printer assigns.
pub fn create_permute_cast(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    loc: &str,
    input: ValueId,
    dst_order: DimsOrder,
    mem_perm: DimsOrder,
) -> Result<OpId, String> {
    let in_ty = ctx.value(input).ty.clone();
    // applyPerm(inMemShape, memPerm) — outMem[i] = inMem[perm[i]]
    let in_mem = in_ty.mem_shape();
    let out_mem: crate::vpux::ir::types::MemShape = mem_perm
        .to_permutation()
        .iter()
        .map(|d| in_mem[d.0 as usize])
        .collect();
    let out_shape = dst_order.to_logical_order(&out_mem);
    let out_ty = NdType::new(out_shape, dst_order, in_ty.elem_type, in_ty.mem_kind);
    let op = crate::vpux::ir::create_op_at(
        ctx,
        PERMUTE_CAST(),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        pos,
    );
    // the mem_perm spelling: the BARE canonical name (the
    // parse_order_attr readers' form) or the perm-array spelling for
    // non-canonical orders — the printer resolves both to the #NAME /
    // #map alias forms
    let mem_perm_text = {
        let name = mem_perm.canonical_name();
        if !name.is_empty() {
            name.to_string()
        } else {
            let perm: Vec<i64> = mem_perm
                .to_permutation()
                .iter()
                .map(|d| d.0 as i64)
                .collect();
            format!(
                "[{}]",
                perm.iter()
                    .map(|p| p.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
    };
    ctx.set_attr(op, "mem_perm", Attribute::Opaque(mem_perm_text));
    ctx.set_attr(
        op,
        "dst_order",
        Attribute::Opaque(order_attr_str(&dst_order)),
    );
    // the resolved-permutation shadows (the parse stamps the same pair
    // — the patterns read the IntArray form)
    let perm_of = |o: &DimsOrder| {
        Attribute::IntArray(o.to_permutation().iter().map(|d| d.0 as i64).collect())
    };
    ctx.set_attr(op, "dst_order_value", perm_of(&dst_order));
    ctx.set_attr(op, "mem_perm_value", perm_of(&mem_perm));
    Ok(op)
}

/// adjust_layouts_utils.cpp:56-62 `changeDimsOrder` — Value::setType to
/// the same type with a new order (strides reset to compact, matching
/// NDTypeInterface::changeDimsOrder).
pub fn change_dims_order(ctx: &mut IrContext, val: ValueId, new_order: DimsOrder) {
    let mut ty = ctx.value(val).ty.clone();
    ty.order = new_order;
    ty.strides = None;
    ctx.values[val.0 as usize].ty = ty;
}

/// mlir::OpOperand::set — swap one operand, maintaining the use list
/// (the substrate form of `input.set(reorderOp.getOutput())`,
/// adjust_layouts_utils.cpp:35).
pub fn set_operand(ctx: &mut IrContext, op: OpId, index: usize, new: ValueId) {
    let old = ctx.op(op).operands[index];
    ctx.values[old.0 as usize].uses.retain(|u| u.op != op);
    ctx.ops[op.0 as usize].operands[index] = new;
    ctx.values[new.0 as usize]
        .uses
        .insert(0, crate::vpux::ir::Use { op, operand: index });
}

/// mlir::Value::replaceAllUsesExcept (IR/Operation.cpp) — the
/// insertReorderForOutput form (the except-set has one member: the
/// just-created Reorder).
pub fn replace_all_uses_except(ctx: &mut IrContext, from: ValueId, to: ValueId, except: OpId) {
    let old_uses = std::mem::take(&mut ctx.values[from.0 as usize].uses);
    let mut moved = Vec::new();
    for u in &old_uses {
        if u.op != except {
            ctx.ops[u.op.0 as usize].operands[u.operand] = to;
            moved.push(*u);
        }
    }
    // the surviving uses of `from` keep their relative order
    let remaining: Vec<crate::vpux::ir::Use> =
        old_uses.into_iter().filter(|u| u.op == except).collect();
    ctx.values[from.0 as usize].uses = remaining;
    // prepend the moved uses onto the new value (splice-onto-front, same
    // as replaceAllUsesWith)
    let mut new_uses = moved;
    new_uses.extend(ctx.values[to.0 as usize].uses.iter().copied());
    ctx.values[to.0 as usize].uses = new_uses;
}

/// IE::TransposeOp order resolution — the shared `getOrder` utility
/// (dialect/IE/IR/ops/transpose.cpp:22-55): the order is EITHER the
/// `order_value` attr (the canonicalized form ConvertConstToAttr builds)
/// or a constant `order` operand (the imported form), never both; an
/// empty const order means the reversed-dims default.
pub fn transpose_order(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    let od = ctx.op(op);
    let attr_form = ctx
        .get_attr(op, "order")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec());
    let operand_form = od.operands.get(1).and_then(|&v| {
        let def = ctx.defining_op(v)?;
        if ctx.op(def).name != OpName::new("const", "Declare") {
            // :42-44 "Only constant input is supported"
            return None;
        }
        // the raw const content window, read as the const's element type
        let bytes = ctx
            .op(def)
            .attrs
            .get("content_bytes")
            .and_then(|a| a.as_byte_slice())?;
        let elem = ctx.value(v).ty.elem_type;
        let width = (elem.bit_width() / 8) as usize;
        if bytes.len() % width != 0 {
            return None;
        }
        let mut vals = Vec::with_capacity(bytes.len() / width);
        for chunk in bytes.chunks_exact(width) {
            let mut b = [0u8; 8];
            b[..width].copy_from_slice(chunk);
            vals.push(i64::from_le_bytes(b));
        }
        Some(vals)
    });
    match (attr_form, operand_form) {
        // :35-37 "Ambiguous order representation" — the err surfaces as
        // a None (matchFailed in the callers)
        (Some(_), Some(_)) => None,
        (a, b) => a.or(b),
    }
}

/// transpose.cpp:28-33 `getDefaultOrder` — the reversed dims.
pub fn transpose_default_order(rank: usize) -> Vec<i64> {
    (0..rank as i64).rev().collect()
}

/// The full `getOrder` (transpose.cpp:22-55): resolve the order and apply
/// the empty-const default; Err mirrors the two errorAt cases.
pub fn transpose_get_order(ctx: &IrContext, op: OpId) -> Result<Vec<i64>, String> {
    let rank = ctx.value(ctx.op(op).operands[0]).ty.shape.rank();
    match transpose_order(ctx, op) {
        Some(order) if order.is_empty() => Ok(transpose_default_order(rank)),
        Some(order) => Ok(order),
        // :46-48 "Missed order representation"
        None => Err("TransposeOp missed order representation".to_string()),
    }
}

// ---------------------------------------------------------------------------
// utils/permute_utils.cpp — the shared order/permutation helpers
// ---------------------------------------------------------------------------

/// utils/permute_utils.cpp:133-143 `getPermutationFromOrders(in, out)`: for
/// each memory position i (of the OUT order's dim there), the IN order's
/// position of that dim — the memory-space permutation.
pub fn get_permutation_from_orders(in_order: &DimsOrder, out_order: &DimsOrder) -> Vec<i64> {
    let mut mem_perm = vec![0i64; out_order.num_dims()];
    for (i, &d) in out_order.to_permutation().iter().enumerate() {
        mem_perm[i] = in_order.dim_pos(d).unwrap() as i64;
    }
    mem_perm
}

/// `applyPerm(shape, perm)` (utils/permute_utils.cpp:41-46): out[i] =
/// shape[perm[i]].
pub fn apply_perm<T: Copy>(shape: &[T], perm: &[i64]) -> Vec<T> {
    perm.iter().map(|&p| shape[p as usize]).collect()
}

// ---------------------------------------------------------------------------
// IE.AffineReshapeOp accessors + builders (shape_manipulation.td def
// IE_AffineReshapeOp: operand input, attrs dim_mapping (array-of-arrays)
// + shape_value (IntArray)). The substrate encodes dim_mapping as the
// StrArray of comma-joined groups (the recorded judgment from
/// ConvertToAffineReshape's landing).
// ---------------------------------------------------------------------------

/// parseIntArrayOfArrayAttr<int64_t>(dim_mapping).
pub fn ar_dim_mapping(ctx: &IrContext, op: OpId) -> Result<Vec<Vec<i64>>, String> {
    match ctx.get_attr(op, "dim_mapping") {
        Some(Attribute::StrArray(groups)) => groups
            .iter()
            .map(|g| {
                if g.is_empty() {
                    return Ok(vec![]);
                }
                g.split(',')
                    .map(|v| {
                        v.trim()
                            .parse::<i64>()
                            .map_err(|e| format!("dim_mapping group '{g}': {e}"))
                    })
                    .collect()
            })
            .collect(),
        _ => Err("AffineReshape missed dim_mapping".to_string()),
    }
}

/// getIntArrayOfArray(dim_mapping) — the StrArray of comma-joined groups.
pub fn ar_dim_mapping_attr(mapping: &[Vec<i64>]) -> Attribute {
    Attribute::StrArray(
        mapping
            .iter()
            .map(|g| {
                g.iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .collect(),
    )
}

/// IE::AffineReshapeOp::create(rewriter, loc, input, dimMappingAttr,
/// shapeValueAttr) — the result type carries shape_value's shape and the
/// inferred output LAYOUT (const/utils/affine_reshape.cpp:137-171 — the
/// caller supplies it; `order` is that layout).
pub fn create_affine_reshape(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    loc: &str,
    input: ValueId,
    dim_mapping: &[Vec<i64>],
    out_shape: &[i64],
    out_order: DimsOrder,
) -> OpId {
    let elem = ctx.value(input).ty.elem_type;
    let mut out_ty = NdType::new(
        Shape(out_shape.to_vec()),
        out_order,
        elem,
        ctx.value(input).ty.mem_kind,
    );
    // the AR preserves the element type INCLUDING its quant decoration
    // (the quantized-element reshape case — MoveLUTQuantizeCast's
    // product carries !lutType through the moved reshape)
    out_ty.quant = ctx.value(input).ty.quant.clone();
    let op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "AffineReshape"),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(op, "dim_mapping", ar_dim_mapping_attr(dim_mapping));
    ctx.set_attr(op, "shape_value", Attribute::IntArray(out_shape.to_vec()));
    op
}

/// propagate_transpose_affine_reshape_common.cpp:26-31
/// `doesAffineReshapeChangeRank`.
pub fn does_affine_reshape_change_rank(ctx: &IrContext, op: OpId) -> bool {
    let in_rank = ctx.value(ctx.op(op).operands[0]).ty.shape.rank();
    let out_rank = ctx.value(ctx.op(op).results[0]).ty.shape.rank();
    in_rank != out_rank
}

/// propagate_transpose_affine_reshape_common.cpp:44-54
/// `invertDimMappingWithAxesNotSplitOrMerged`: out dim → the in dim that
/// maps to it with an equal extent.
pub fn invert_dim_mapping_with_axes_not_split_or_merged(
    dim_mapping: &[Vec<i64>],
    affine_in_shape: &[i64],
    affine_out_shape: &[i64],
) -> Vec<i64> {
    let mut inverted = vec![0i64; affine_out_shape.len()];
    for (in_dim, dims_arr) in dim_mapping.iter().enumerate() {
        for &out_dim in dims_arr {
            if affine_in_shape[in_dim] == affine_out_shape[out_dim as usize] {
                inverted[out_dim as usize] = in_dim as i64;
                break;
            }
        }
    }
    inverted
}

/// propagate_transpose_affine_reshape_common.cpp:56-88
/// `areModifiedAxesSplitOrMerged` (swapOrder=false: the AffineReshape
/// FEEDS the op — modified axes are OUTPUT axes; true: the op feeds the
/// AffineReshape — modified axes are INPUT axes).
pub fn are_modified_axes_split_or_merged(
    dim_mapping: &[Vec<i64>],
    affine_in_shape: &[i64],
    affine_out_shape: &[i64],
    modified_axes: &std::collections::BTreeSet<i64>,
    swap_order: bool,
) -> bool {
    for (in_idx, mapped_dim) in dim_mapping.iter().enumerate() {
        for &out_idx in mapped_dim {
            let out_idx = out_idx as usize;
            if swap_order {
                if modified_axes.contains(&(in_idx as i64))
                    && affine_out_shape[out_idx] != 1
                    && affine_in_shape[in_idx] != affine_out_shape[out_idx]
                {
                    return true;
                }
            } else if modified_axes.contains(&(out_idx as i64))
                && affine_in_shape[in_idx] != 1
                && affine_in_shape[in_idx] != affine_out_shape[out_idx]
            {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// IE/utils/concat_utils.cpp + elem_type_info_utils.cpp — the concat-axis
// helpers (MoveThroughConcat / ConcatReshapeConcat / the maintain-pattern
// gate of optimize-reorders)
// ---------------------------------------------------------------------------

/// concat_utils.cpp:14-28 `getConcatAxes`: the axes where any input's
/// extent differs from the output's.
pub fn get_concat_axes(ctx: &IrContext, concat: OpId) -> std::collections::BTreeSet<i64> {
    let out_shape = ctx.value(ctx.op(concat).results[0]).ty.shape.raw().to_vec();
    let mut axes = std::collections::BTreeSet::new();
    for &input in &ctx.op(concat).operands {
        let in_shape = ctx.value(input).ty.shape.raw();
        for (ind, &os) in out_shape.iter().enumerate() {
            if in_shape.get(ind).copied().unwrap_or(-1) != os {
                axes.insert(ind as i64);
            }
        }
    }
    axes
}

/// elem_type_info_utils.cpp:370-386 `getConcatAxesFromOffsets` — the same
/// walk over the static-offsets form (the substrate's Concat carries
/// per-input `static_offsets` as one IntArray attr of concatenated rows).
pub fn get_concat_axes_from_offsets(
    ctx: &IrContext,
    concat: OpId,
    out_shape: &[i64],
) -> std::collections::BTreeSet<i64> {
    let mut axes = std::collections::BTreeSet::new();
    for &input in &ctx.op(concat).operands {
        let in_shape = ctx.value(input).ty.shape.raw();
        for (ind, &os) in out_shape.iter().enumerate() {
            if in_shape.get(ind).copied().unwrap_or(-1) != os {
                axes.insert(ind as i64);
            }
        }
    }
    axes
}

/// concat_utils.cpp:98-110 `inferConcatOffsets`: the running offset on the
/// concat dim, zeros elsewhere.
pub fn infer_concat_offsets(input_shapes: &[Vec<i64>], concat_dim: i64) -> Vec<Vec<i64>> {
    let rank = input_shapes[0].len();
    let mut offsets = vec![vec![0i64; rank]; input_shapes.len()];
    let mut current = 0i64;
    for (idx, shape) in input_shapes.iter().enumerate() {
        offsets[idx][concat_dim as usize] = current;
        current += shape[concat_dim as usize];
    }
    offsets
}

/// concat_utils.cpp:31-96 `inferOutputShapeAfterAffineReshapeBeforeConcat`
/// — the three-pattern shape inference (returns None on the negative
/// split scenario).
pub fn infer_output_shape_after_affine_reshape_before_concat(
    cur_input_shape: &[i64],
    concat_axes: &std::collections::BTreeSet<i64>,
    affine_out_shape: &[i64],
    dim_mapping: &[Vec<i64>],
) -> Option<(i64, Vec<i64>)> {
    if concat_axes.len() != 1 {
        return None;
    }
    let concat_axis = *concat_axes.iter().next().unwrap();
    let concat_dim_mapping = &dim_mapping[concat_axis as usize];
    let mut new_concat_axis = concat_dim_mapping[0];
    let mut new_concat_axis_size: i64 = 1;
    let mut new_affine_out_shape = affine_out_shape.to_vec();

    if concat_dim_mapping.len() > 1 {
        let mut accumu_val: i64 = 1;
        let mut axis_found = false;
        for &dim in concat_dim_mapping {
            if !axis_found && affine_out_shape[dim as usize] > 1 {
                axis_found = true;
                new_concat_axis = dim;
            } else {
                accumu_val *= affine_out_shape[dim as usize];
            }
        }
        // the Pattern-3 negative scenario
        if cur_input_shape[concat_axis as usize] % accumu_val != 0 {
            return None;
        }
        new_concat_axis_size = cur_input_shape[concat_axis as usize] / accumu_val;
    } else {
        // Patterns 1 & 2: the merged size of every in dim that maps
        // alone onto the concat axis
        for (dim_idx, cur_mapping) in dim_mapping.iter().enumerate() {
            if cur_mapping.len() == 1 && cur_mapping[0] == new_concat_axis {
                new_concat_axis_size *= cur_input_shape[dim_idx];
            }
        }
    }
    new_affine_out_shape[new_concat_axis as usize] = new_concat_axis_size;
    Some((new_concat_axis, new_affine_out_shape))
}

/// propagate_transpose_affine_reshape_common.hpp:28-90
/// `findSingleOpFromLargestInput<OpType>`: exactly one max-size input on
/// the concat axis, that input defined by the target op, no other input
/// so defined.
pub fn find_single_op_from_largest_input(
    ctx: &IrContext,
    inputs: &[ValueId],
    modified_axes: &std::collections::BTreeSet<i64>,
    target: &OpName,
) -> Option<OpId> {
    if modified_axes.len() != 1 {
        return None;
    }
    let concat_axis = *modified_axes.iter().next().unwrap() as usize;
    let mut infos: Vec<(ValueId, i64)> = inputs
        .iter()
        .map(|&v| {
            let s = ctx.value(v).ty.shape.raw();
            (v, s.get(concat_axis).copied().unwrap_or(0))
        })
        .collect();
    // llvm::sort descending on the concat-axis size
    infos.sort_by(|a, b| b.1.cmp(&a.1));
    let max_size = infos[0].1;
    if infos.iter().filter(|i| i.1 == max_size).count() > 1 {
        return None;
    }
    let target_def = ctx
        .defining_op(infos[0].0)
        .filter(|&d| ctx.op(d).name == *target)?;
    for info in &infos[1..] {
        if let Some(d) = ctx.defining_op(info.0) {
            if ctx.op(d).name == *target {
                return None;
            }
        }
    }
    Some(target_def)
}

#[cfg(test)]
mod const_bytes_at_type_tests {
    use super::const_bytes_at_type;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, IrContext, OpBuilder, OpName};

    fn f16_4d(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn declare_with_bytes(
        ctx: &mut IrContext,
        ty: NdType,
        bytes: Vec<u8>,
    ) -> crate::vpux::ir::OpId {
        let mb = ctx.module_block();
        let body = {
            let mut b = OpBuilder::new(ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        let c = {
            let mut b = OpBuilder::new(ctx);
            let c = b.create(OpName::new("const", "Declare"), vec![], vec![ty], body);
            let _ = b.create(OpName::new("func", "return"), vec![], vec![], body);
            c
        };
        let shared: std::sync::Arc<[u8]> = bytes.into();
        ctx.set_attr(c, "content", Attribute::Bytes(shared.clone()));
        ctx.set_attr(c, "content_bytes", Attribute::Bytes(shared));
        c
    }

    /// LFM ROUND 30 (the pad-window class): the const read expands a
    /// SYMBOLIC splat to the result type's extent — `Content::copyTo`
    /// reads through `fillBuf` (const/utils/content.cpp:95-110), whose
    /// `src.size() == 1` arm fills type.numElements() values with the
    /// single element at the final elem; the copyTo target's size is
    /// the content type's total alloc size (VPUASM/ops/const_buffer.cpp
    /// :18-26). The pass-created pad consts carry the one-element
    /// window under the FULL type ([1,1,1,1151] f16 — the
    /// create_const_content form whose `lit_splat_count` the
    /// affine_reshape fold drops), so the pool packs 2,302 B of the
    /// splat value, not the 2-B base window.
    #[test]
    fn splat_window_expands_to_the_type_extent() {
        let mut ctx = IrContext::default();
        // the pad const: a 2-B f16 splat base under [1,1,1,1151]
        let c = declare_with_bytes(&mut ctx, f16_4d(vec![1, 1, 1, 1151]), vec![0, 0]);
        let out = const_bytes_at_type(&ctx, c).unwrap();
        assert_eq!(out.len(), 2_302, "the splat fills the type extent");
        assert!(out.iter().all(|&b| b == 0), "the splat value fills");

        // the same splat over an f32 storage: the materialize cast
        // runs on the single element, THEN the fill (the fold chain's
        // f32-base form)
        let c32 = declare_with_bytes(&mut ctx, f16_4d(vec![1, 1, 1, 1151]), vec![0; 4]);
        ctx.set_attr(c32, "storage_elem", Attribute::Str("f32".into()));
        let out32 = const_bytes_at_type(&ctx, c32).unwrap();
        assert_eq!(out32.len(), 2_302, "the cast splat element fills");
        assert!(out32.iter().all(|&b| b == 0));

        // a one-element TYPE keeps its window verbatim (count 1)
        let unit = declare_with_bytes(&mut ctx, f16_4d(vec![1, 1, 1, 1]), vec![0x10, 0x20]);
        let out_unit = const_bytes_at_type(&ctx, unit).unwrap();
        assert_eq!(out_unit, vec![0x10, 0x20]);

        // a DENSE window passes through unchanged
        let dense = declare_with_bytes(
            &mut ctx,
            f16_4d(vec![1, 1, 1, 4]),
            vec![0, 1, 2, 3, 4, 5, 6, 7],
        );
        let out_dense = const_bytes_at_type(&ctx, dense).unwrap();
        assert_eq!(out_dense, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }
}
