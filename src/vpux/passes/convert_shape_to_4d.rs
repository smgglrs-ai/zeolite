//! ConvertShapeTo4DPass — 1:1 from
//! `dialect/IE/transforms/passes/convert_shape_to_4d.cpp`
//! (`IE::arch40xx::buildDefaultHWPipeline` members at
//! NPU40XX/dialect/IE/transforms/pipelines.cpp:250 + :477 — the pass runs
//! TWICE in the pinned pipeline; the second run is a no-op by
//! construction: after the first, every dynamically-checked op is legal).
//!
//! Translated here (corpus-driven, per the wave-4 sub-increment list):
//! - the type converter + reshape materializer (safeRunOnFunc,
//!   convert_shape_to_4d.cpp:4200-4234, 4109-4180);
//! - the dynamic-legality table (:4262-4817): the isLegalOp / isLegalDynamicOp
//!   / is4DLegalOp / isLegalEltwiseOp families, SoftMax, Transpose, Gather,
//!   Split, Reduce, Broadcast — plus LOUD stubs for the special predicates
//!   not yet transcribed (an op whose predicate is a stub is treated as
//!   illegal, so the missing converter fails loudly, never silently);
//! - GenericConverter (convertGeneric :731-749 + convertWith2Inputs
//!   :796-935, incl. the Multiply tryAndConvert2NCEShape channel move).
//!
//! The specialized converters the corpus does not reach (Softmax, Gather,
//! Transpose, Split, Concat, TopK, MVN6, StridedSlice, Tile, LSTM*, Pad,
//! Roll, Reverse, ...) stay recorded gaps: their legality predicates ARE
//! transcribed, so an op that would need them surfaces as the pass's loud
//! partial-conversion failure naming the op.

use crate::vpux::dialect::ie;
use crate::vpux::dialect::ie_shape::{
    align_shape_to_4d, align_shape_to_reference_shape_size, align_shapes, get_dim_map_generic,
    get_dim_merge_map_with_2_inputs, get_dim_merge_map_with_3_inputs, get_merged_shape_and_axes,
    is_trivial_dim, nce_alignment, try_and_convert_2_nce_shape, MergeMap, TARGET_TENSOR_DIM,
};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, LegalityFn, MatFn, TypeConverter,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

use std::collections::HashMap;

/// The pass options (createConvertShapeTo4DPass(forceConvertGatherTo4D,
/// enableShapeVerification, log) — the NPU40XX default-hw values are
/// false/false; the second pinned site (:250) passes
/// enableShapeVerification=true, which only sets a module attribute).
pub struct ConvertShapeTo4DPass {
    pub force_convert_gather_to_4d: bool,
    pub enable_shape_verification: bool,
}

impl Default for ConvertShapeTo4DPass {
    fn default() -> Self {
        ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: false,
        }
    }
}

/// convert_shape_to_4d.cpp:4204-4230 — the main type converter's
/// addConversion: getDimMapGenericReifyingIfNeeded + alignShapeTo4D, the
/// type kept when the shape is unchanged. (The unbounded >4D keep is the
/// dynamic-shape guard; the corpus is static. The per-axis-quantized
/// elem-type axis shift :4218-4222 needs quant element types the
/// substrate does not model yet — recorded gap, no corpus reach.)
fn convert_type_4d(ty: &NdType) -> NdType {
    let shape = ty.shape.raw();
    if shape.len() > TARGET_TENSOR_DIM && ty.shape.is_dynamic() {
        return ty.clone();
    }
    let dim_mapper = get_dim_map_generic(shape);
    let new_shape = align_shape_to_4d(shape, &dim_mapper, false);
    if shape == new_shape.as_slice() {
        return ty.clone();
    }
    NdType::new(
        Shape(new_shape),
        DimsOrder::from_num_dims(TARGET_TENSOR_DIM),
        ty.elem_type,
        ty.mem_kind,
    )
}

/// buildReshapeMaterializer (convert_shape_to_4d.cpp:4109-4180) — the
/// non-per-axis, non-bounded path: createOrFold<IE::ReshapeOp> at
/// appendLoc(loc, "target"/"target_N") (the per-materializer call counts,
/// :4107-4115). Const inputs fold (reshape.cpp:129-132) through
/// [`ie::create_or_fold_reshape`].
fn build_reshape_materializer(suffix: &'static str) -> MatFn {
    std::rc::Rc::new(
        move |ctx: &mut IrContext,
              pos: crate::vpux::ir::InsertPos,
              loc: &str,
              dst: &NdType,
              input: ValueId,
              counts: &mut HashMap<String, u32>| {
            // The reference keeps separate counts per materializer
            // (:4231-4234); keying by (loc, suffix) is the same
            // disambiguation.
            let count = counts.entry(format!("{loc}::{suffix}")).or_insert(0);
            let new_loc = if *count == 0 {
                ie::append_loc_str(loc, suffix)
            } else {
                format!("{}.{suffix}_{count}", loc)
            };
            *count += 1;
            let shape = dst.shape.raw().to_vec();
            Ok(ie::create_or_fold_reshape(ctx, pos, &new_loc, input, shape))
        },
    )
}

// ---------------------------------------------------------------------------
// GenericConverter (convert_shape_to_4d.cpp:751-935)
// ---------------------------------------------------------------------------

/// One GenericConverter<ConcreteOp> instance: the root op name, whether
/// the 2-input path applies (convertWith2Inputs :796-935), and the
/// Multiply-only NCE channel move (:879-883).
pub struct GenericConverter {
    pub root: OpName,
    pub two_input: bool,
    pub nce_shape_move: bool,
}

impl ConversionPattern for GenericConverter {
    fn name(&self) -> &'static str {
        "ConvertShapeTo4DPass::GenericConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:751-935"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        // isPerAxisQuantizedOp (:688-695): the substrate element universe
        // has no per-axis quantized types — always false on the corpus.
        if self.two_input {
            convert_with_2_inputs(op, rw, self.nce_shape_move)
        } else {
            convert_generic(op, rw)
        }
    }
}

/// convertGeneric (convert_shape_to_4d.cpp:731-749): clone with the
/// remapped (adaptor) operands, result types set to the CONVERTED types,
/// replace.
fn convert_generic(op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
    let operands = rw.remapped_operands(op)?;
    let result_tys: Vec<NdType> = rw
        .ctx
        .op(op)
        .results
        .iter()
        .map(|&r| rw.convert_type_current(&rw.ctx.value(r).ty))
        .collect();
    let new = rw.clone_op(op, operands, result_tys);
    let results: Vec<ValueId> = rw.ctx.op(new).results.clone();
    rw.replace_op(op, &results);
    Ok(true)
}

/// convertWith2Inputs (convert_shape_to_4d.cpp:796-935).
fn convert_with_2_inputs(
    op: OpId,
    rw: &mut ConversionDriver,
    nce_shape_move: bool,
) -> Result<bool, String> {
    let operands = rw.remapped_operands(op)?; // newArgs.getOperands()
    let (input1, input2) = (rw.ctx.op(op).operands[0], rw.ctx.op(op).operands[1]); // ORIGINALs

    let shape_one: Vec<i64> = rw.ctx.value(input1).ty.shape.raw().to_vec();
    let shape_two: Vec<i64> = rw.ctx.value(input2).ty.shape.raw().to_vec();
    let orig_output_shape: Vec<i64> = rw
        .ctx
        .value(rw.ctx.op(op).results[0])
        .ty
        .shape
        .raw()
        .to_vec();

    let elem_type = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
    let alignment = nce_alignment(elem_type.bit_width());
    let non_trivial_orig_output_shape_dims = orig_output_shape.iter().filter(|&&d| d > 1).count();
    let first_non_trivial_index = orig_output_shape
        .iter()
        .position(|&d| d > 1)
        .unwrap_or(orig_output_shape.len());

    let mut extend_on_h = false;
    // If the dim on firstNonTrivialIndex is aligned, extending on H is
    // more friendly to NCE ops (:824-831).
    if orig_output_shape.len() < TARGET_TENSOR_DIM
        && non_trivial_orig_output_shape_dims > 0
        && first_non_trivial_index == 1
        && orig_output_shape[first_non_trivial_index] % alignment == 0
    {
        extend_on_h = true;
    }
    if rw.ctx.op(op).name == ie::MULTIPLY() && non_trivial_orig_output_shape_dims > 1 {
        // :832-834 — AddOp in the reference; the substrate keeps the same
        // special case for Add only.
        extend_on_h = false;
    }
    if rw.ctx.op(op).name == OpName::new("IE", "Add") && non_trivial_orig_output_shape_dims > 1 {
        extend_on_h = false;
    }
    // hasUnboundedOperand (:835, dynamic-shape guard — static corpus).

    let mut in_shape1 = shape_one.clone();
    let mut in_shape2 = shape_two.clone();
    // Align dims (:844-853)
    if in_shape1.len() != in_shape2.len() {
        extend_on_h = false;
        // origOp->hasAttr("auto_broadcast") — PRESENCE, not the value
        let auto_broadcast = rw.ctx.get_attr(op, "auto_broadcast").is_some();
        if in_shape1.len() < in_shape2.len() {
            align_shapes(&mut in_shape1, &in_shape2, auto_broadcast)?;
        } else {
            align_shapes(&mut in_shape2, &in_shape1, auto_broadcast)?;
        }
    }

    let mut dims_can_merge = match get_dim_merge_map_with_2_inputs(&in_shape1, &in_shape2) {
        Ok(m) => m,
        // Cannot compute a broadcast-compatible 4D mapping — leave the op
        // unconverted (:866-870).
        Err(_) => return Ok(false),
    };

    let mut new_in_shape1 = align_shape_to_4d(&in_shape1, &dims_can_merge, extend_on_h);
    let mut new_in_shape2 = align_shape_to_4d(&in_shape2, &dims_can_merge, extend_on_h);

    // The NCE-friendly axis move — MultiplyOp only (:879-883).
    if nce_shape_move {
        try_and_convert_2_nce_shape(&mut new_in_shape1, &mut new_in_shape2, &mut dims_can_merge);
    }

    let mut new_in1 = operands[0];
    let mut new_in2 = operands[1];
    if new_in_shape1 != shape_one {
        new_in1 = create_reshape_rw(rw, op, "reshape_lhs", new_in1, new_in_shape1);
    }
    if new_in_shape2 != shape_two {
        new_in2 = create_reshape_rw(rw, op, "reshape_rhs", new_in2, new_in_shape2);
    }

    // (:909-931) clone with the new operands; each result type is the
    // 4D-aligned form of the ORIGINAL result shape under the merge map,
    // then reshaped back to the original shape (identity folds away —
    // createOrFold, hence the reference's `resultReshapeOp == result`
    // check).
    let orig_results: Vec<ValueId> = rw.ctx.op(op).results.clone();
    let mut out_tys: Vec<NdType> = Vec::with_capacity(orig_results.len());
    for &r in &orig_results {
        let orig_shape: Vec<i64> = rw.ctx.value(r).ty.shape.raw().to_vec();
        let new_out_shape = align_shape_to_4d(&orig_shape, &dims_can_merge, extend_on_h);
        let ty = rw.ctx.value(r).ty.clone();
        out_tys.push(NdType::new(
            Shape(new_out_shape),
            DimsOrder::from_num_dims(TARGET_TENSOR_DIM),
            ty.elem_type,
            ty.mem_kind,
        ));
    }
    let new_op = rw.clone_op(op, vec![new_in1, new_in2], out_tys);
    let new_results: Vec<ValueId> = rw.ctx.op(new_op).results.clone();
    let mut replacements: Vec<ValueId> = Vec::with_capacity(new_results.len());
    for (i, &result) in new_results.iter().enumerate() {
        let orig_shape: Vec<i64> = rw.ctx.value(orig_results[i]).ty.shape.raw().to_vec();
        let reshape_out =
            create_reshape_rw(rw, op, &format!("reshape_out_{i}"), result, orig_shape);
        replacements.push(reshape_out);
    }
    rw.replace_op(op, &replacements);
    Ok(true)
}

/// AttentionOpConverter<IE::AttentionDMAOp> (convert_shape_to_4d.cpp:1447-1562):
/// reshapeTo4D every present operand (fillWithOnes, createOrFold —
/// const inputs fold), clone with the 4D result types, reshapeBack each
/// result (identity folds away). The pattern uses the ORIGINAL operands
/// (no adaptor remapping — the C++ reads origOp.getInputQ() etc.
/// directly).
pub struct AttentionDmaConverter;

impl ConversionPattern for AttentionDmaConverter {
    fn name(&self) -> &'static str {
        "AttentionOpConverter<IE::AttentionDMAOp>"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:1447-1562"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "AttentionDMA"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        // getMaxInRank > 4 throws (:1474-1477)
        if rw
            .ctx
            .op(op)
            .operands
            .iter()
            .any(|&v| rw.ctx.value(v).ty.shape.raw().len() > TARGET_TENSOR_DIM)
        {
            return Err("Unimplemented >4D->4D convert (AttentionDMA)".to_string());
        }
        // reshapeTo4D (:1480-1506) — fillWithOnes, createOrFold
        let operands: Vec<ValueId> = rw.ctx.op(op).operands.clone();
        let mut new_operands = Vec::with_capacity(operands.len());
        for (i, &v) in operands.iter().enumerate() {
            let ty = rw.ctx.value(v).ty.clone();
            if ty.shape.raw().len() == TARGET_TENSOR_DIM {
                new_operands.push(v);
                continue;
            }
            let mut shape = ty.shape.raw().to_vec();
            let pad = TARGET_TENSOR_DIM - shape.len();
            let mut padded = vec![1i64; pad];
            padded.append(&mut shape);
            new_operands.push(create_reshape_rw(
                rw,
                op,
                &format!("reshape_in{i}"),
                v,
                padded,
            ));
        }
        // the clone's result types: fillWithOnes of the originals
        let orig_results: Vec<ValueId> = rw.ctx.op(op).results.clone();
        let mut out_tys = Vec::with_capacity(orig_results.len());
        for &r in &orig_results {
            let ty = rw.ctx.value(r).ty.clone();
            let mut shape = ty.shape.raw().to_vec();
            let pad = TARGET_TENSOR_DIM - shape.len();
            let mut padded = vec![1i64; pad];
            padded.append(&mut shape);
            out_tys.push(NdType::new(
                Shape(padded),
                DimsOrder::from_num_dims(TARGET_TENSOR_DIM),
                ty.elem_type,
                ty.mem_kind,
            ));
        }
        let new_op = rw.clone_op(op, new_operands, out_tys);
        let new_results: Vec<ValueId> = rw.ctx.op(new_op).results.clone();
        // reshapeBack (:1509-1523) — createOrFold, identity folds
        let mut replacements = Vec::with_capacity(new_results.len());
        for (i, &r) in new_results.iter().enumerate() {
            let orig_shape: Vec<i64> = rw.ctx.value(orig_results[i]).ty.shape.raw().to_vec();
            replacements.push(create_reshape_rw(
                rw,
                op,
                &format!("reshape_out_{i}"),
                r,
                orig_shape,
            ));
        }
        rw.replace_op(op, &replacements);
        Ok(true)
    }
}

/// createReshape (convert_shape_to_4d.cpp:481-490) — createOrFold with
/// takeOpLoc.
fn create_reshape_rw(
    rw: &mut ConversionDriver,
    anchor: OpId,
    suffix: &str,
    input: ValueId,
    shape: Vec<i64>,
) -> ValueId {
    let loc = ie::take_op_loc(rw.ctx, anchor, suffix);
    ie::create_or_fold_reshape(
        rw.ctx,
        crate::vpux::ir::InsertPos::Before(anchor),
        &loc,
        input,
        shape,
    )
}

// ---------------------------------------------------------------------------
// TransposeConverter (convert_shape_to_4d.cpp:2613-2656) + the merged-
// permutation helpers (utils/permute_utils.cpp:167-289) — STAGE28-GQA:
// the RoPE 5D transposes reach the >4D arm.
// ---------------------------------------------------------------------------

/// normalizePermutation (permute_utils.cpp:167-177): re-index the
/// permutation onto 0..n-1 by rank.
fn normalize_permutation(vec: &mut [u32]) {
    let mut sorted = vec.to_vec();
    sorted.sort_unstable();
    for v in vec.iter_mut() {
        let pos = sorted.iter().position(|&s| s == *v).unwrap();
        *v = pos as u32;
    }
}

/// vpux::getMergedPermutationAndShape (permute_utils.cpp:180-249): drop
/// the size-1 dims from the shape and the permutation, then (when the
/// surviving rank still exceeds `rank`) merge dims that stay adjacent
/// before and after the permutation.
pub fn get_merged_permutation_and_shape(
    in_shape: &[i64],
    order: &[i64],
    rank: usize,
) -> (Vec<u32>, Vec<i64>) {
    // origPermVec = DimsOrder::fromAffineMap(permutation).toPermutation()
    // — the order array itself (the input dims in output order)
    let orig_perm_vec: Vec<usize> = order.iter().map(|&d| d as usize).collect();

    // Dims with size 1 are dropped (:193-206)
    let perm_vec: Vec<u32> = orig_perm_vec
        .iter()
        .filter(|&&d| in_shape[d] != 1)
        .map(|&d| d as u32)
        .collect();
    let shape_vec: Vec<i64> = in_shape.iter().copied().filter(|&d| d != 1).collect();
    let mut perm_vec = perm_vec;
    normalize_permutation(&mut perm_vec);

    if shape_vec.len() < rank {
        return (perm_vec, shape_vec);
    }

    // Merge dims that are adjacent before and after permutation
    // (:215-247). mergedShape is keyed ascending; mergedPermutation
    // lists the group heads in permutation order.
    let mut merged_permutation: Vec<u32> = Vec::new();
    let mut merged_shape_map: std::collections::BTreeMap<u32, i64> = Default::default();
    let mut j;
    let mut remaining_rank = perm_vec.len() as i64;
    let mut i = 0;
    while i < perm_vec.len() {
        let mut dim_size = shape_vec[perm_vec[i] as usize];
        j = i + 1;
        while j < perm_vec.len() && perm_vec[j - 1] + 1 == perm_vec[j] {
            if remaining_rank < rank as i64 {
                break;
            }
            dim_size *= shape_vec[perm_vec[j] as usize];
            remaining_rank -= 1;
            j += 1;
        }
        merged_shape_map.insert(perm_vec[i], dim_size);
        merged_permutation.push(perm_vec[i]);
        i = j;
    }
    let merged_shape: Vec<i64> = merged_shape_map.values().copied().collect();
    normalize_permutation(&mut merged_permutation);
    (merged_permutation, merged_shape)
}

/// vpux::extendPermutationAndShape (permute_utils.cpp:252-289): pad the
/// permutation/shape to the target rank with leading 1-dims (the 2D
/// special case puts the dims on N and W for the NCE/MaxPool forms).
fn extend_permutation_and_shape(
    permutation: &mut Vec<u32>,
    shape: &mut Vec<i64>,
    target_rank: usize,
) {
    const TENSOR_4D_RANK: usize = 4;
    let pad_size = target_rank as i64 - permutation.len() as i64;
    if target_rank == TENSOR_4D_RANK && shape.len() == 2 {
        *permutation = vec![0, 3, 2, 1];
        *shape = vec![1, shape[0], 1, shape[1]];
    } else if pad_size > 0 {
        let mut padded_perm = vec![0u32; target_rank];
        let mut padded_shape = vec![0i64; target_rank];
        for i in 0..target_rank {
            if i < pad_size as usize {
                padded_perm[i] = i as u32;
                padded_shape[i] = 1;
            } else {
                padded_perm[i] = permutation[i - pad_size as usize] + pad_size as u32;
                padded_shape[i] = shape[i - pad_size as usize];
            }
        }
        *permutation = padded_perm;
        *shape = padded_shape;
    }
}

/// TransposeConverter (convert_shape_to_4d.cpp:2613-2656): Reshape the
/// input to the merged 4D shape, Transpose with the reduced permutation,
/// Reshape back to the original output shape.
pub struct TransposeConverter;

impl ConversionPattern for TransposeConverter {
    fn name(&self) -> &'static str {
        "ConvertShapeTo4DPass::TransposeConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:2613-2656"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::TRANSPOSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let input = rw.ctx.op(op).operands[0];
        let in_shape: Vec<i64> = rw.ctx.value(input).ty.shape.raw().to_vec();
        let order = ie::transpose_order(rw.ctx, op)
            .ok_or_else(|| "TransposeOp missed order representation".to_string())?;
        let (mut merged_permutation, mut merged_shape) =
            get_merged_permutation_and_shape(&in_shape, &order, TARGET_TENSOR_DIM);
        extend_permutation_and_shape(
            &mut merged_permutation,
            &mut merged_shape,
            TARGET_TENSOR_DIM,
        );

        // inputReshape = createOrFold<IE::ReshapeOp>(input, mergedShape)
        let input_reshape = create_reshape_rw(rw, op, "reshape_in", input, merged_shape.clone());
        // Transpose(inputReshape, reducedPermutation)
        let out_shape: Vec<i64> = merged_permutation
            .iter()
            .map(|&p| merged_shape[p as usize])
            .collect();
        let elem = rw.ctx.value(input).ty.elem_type;
        let transpose = rw.create_before(
            op,
            ie::TRANSPOSE(),
            vec![input_reshape],
            vec![NdType::new(
                Shape(out_shape),
                DimsOrder::from_num_dims(TARGET_TENSOR_DIM),
                elem,
                rw.ctx.value(input).ty.mem_kind,
            )],
        );
        rw.ctx.set_attr(
            transpose,
            "order",
            Attribute::IntArray(merged_permutation.iter().map(|&p| p as i64).collect()),
        );
        let transpose_out = rw.ctx.op(transpose).results[0];
        // outReshape = Reshape(transposeOut, original output shape)
        let output_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let out_reshape = create_reshape_rw(rw, op, "reshape_out", transpose_out, output_shape);
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

/// StridedSliceConverter (convert_shape_to_4d.cpp:1824-1975): the
/// rank<4 arm appends trailing 1-dims to the input (a reshape_in /
/// reshape_out sandwich around the re-masked slice); the >4D arm is a
/// recorded gap (the leading-1-dims slicing needs the type converter's
/// materialization interplay — no corpus path).
pub struct StridedSliceConverter;

impl StridedSliceConverter {
    /// extractValues (strided_slice.cpp:30-40): the const operand wins,
    /// the attr is the fallback.
    fn values(ctx: &IrContext, val: ValueId) -> Option<Vec<i64>> {
        let def = ctx.defining_op(val)?;
        if ctx.op(def).name != OpName::new("const", "Declare") {
            return None;
        }
        let bytes = ctx
            .get_attr(def, "content_bytes")
            .and_then(|a| a.as_byte_slice())?;
        let et = ctx.value(val).ty.elem_type;
        let width: usize = match et {
            ElemType::I64 | ElemType::U64 => 8,
            ElemType::I32 | ElemType::U32 => 4,
            ElemType::I16 | ElemType::U16 => 2,
            ElemType::I1 | ElemType::I8 | ElemType::U8 => 1,
            _ => return None,
        };
        if bytes.len() % width != 0 {
            return None;
        }
        Some(
            bytes
                .chunks_exact(width)
                .map(|c| match et {
                    ElemType::I64 => i64::from_le_bytes(c.try_into().unwrap()),
                    ElemType::I32 => i32::from_le_bytes(c.try_into().unwrap()) as i64,
                    ElemType::I16 => i16::from_le_bytes(c.try_into().unwrap()) as i64,
                    ElemType::I8 => c[0] as i8 as i64,
                    ElemType::U8 => c[0] as i64,
                    ElemType::U16 => u16::from_le_bytes(c.try_into().unwrap()) as i64,
                    ElemType::U32 => u32::from_le_bytes(c.try_into().unwrap()) as i64,
                    ElemType::U64 => u64::from_le_bytes(c.try_into().unwrap()) as i64,
                    ElemType::I1 => (c[0] != 0) as i64,
                    _ => unreachable!("the width match gates the decode set"),
                })
                .collect(),
        )
    }

    fn attr_values(ctx: &IrContext, op: OpId, name: &str) -> Option<Vec<i64>> {
        ctx.get_attr(op, name)
            .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
    }

    fn mask(ctx: &IrContext, op: OpId, name: &str) -> Result<Vec<i64>, String> {
        Self::attr_values(ctx, op, name).ok_or_else(|| format!("IE.StridedSlice without {name}"))
    }
}

impl ConversionPattern for StridedSliceConverter {
    fn name(&self) -> &'static str {
        "ConvertShapeTo4DPass::StridedSliceConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:1824-1975"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::STRIDED_SLICE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let (input, in_shape, out_shape, n_operands) = {
            let od = rw.ctx.op(op);
            let input = od.operands[0];
            (
                input,
                rw.ctx.value(input).ty.shape.raw().to_vec(),
                rw.ctx.value(od.results[0]).ty.shape.raw().to_vec(),
                od.operands.len(),
            )
        };
        let rank = in_shape.len();
        // extractData (:43-48): the operand wins, the attr is the fallback
        let mut begins = if n_operands > 1 {
            Self::values(rw.ctx, rw.ctx.op(op).operands[1]).unwrap_or_default()
        } else {
            Vec::new()
        };
        if begins.is_empty() {
            begins = Self::attr_values(rw.ctx, op, "begins").unwrap_or_default();
        }
        let mut ends = if n_operands > 2 {
            Self::values(rw.ctx, rw.ctx.op(op).operands[2]).unwrap_or_default()
        } else {
            Vec::new()
        };
        if ends.is_empty() {
            ends = Self::attr_values(rw.ctx, op, "ends").unwrap_or_default();
        }
        let mut strides = if n_operands > 3 {
            Self::values(rw.ctx, rw.ctx.op(op).operands[3]).unwrap_or_default()
        } else {
            Vec::new()
        };
        if strides.is_empty() {
            strides = Self::attr_values(rw.ctx, op, "strides").unwrap_or_default();
        }
        if begins.is_empty() || ends.is_empty() || strides.is_empty() {
            return Err("IE.StridedSlice without foldable begins/ends/strides".to_string());
        }
        let loc_dbg = rw.ctx.op(op).loc.clone();
        let mut begin_mask = Self::mask(rw.ctx, op, "begin_mask")?;
        let mut end_mask = Self::mask(rw.ctx, op, "end_mask")?;
        // :1856-1863 — the three extra masks are parsed only when ALL
        // THREE attrs are set (else they stay empty and the append below
        // zero-fills them)
        let extra_set = ["new_axis_mask", "shrink_axis_mask", "ellipsis_mask"]
            .iter()
            .all(|&n| {
                rw.ctx
                    .get_attr(op, n)
                    .and_then(|a| a.as_int_array())
                    .is_some_and(|v| !v.is_empty())
            });
        let mut new_axis_mask = if extra_set {
            Self::mask(rw.ctx, op, "new_axis_mask")?
        } else {
            Vec::new()
        };
        let mut shrink_axis_mask = if extra_set {
            Self::mask(rw.ctx, op, "shrink_axis_mask")?
        } else {
            Vec::new()
        };
        let mut ellipsis_mask = if extra_set {
            Self::mask(rw.ctx, op, "ellipsis_mask")?
        } else {
            Vec::new()
        };
        if rank > TARGET_TENSOR_DIM {
            // The >4D arm (:1868-1928) — the leading dims must be 1 and
            // the slicing needs the type converter's materializations
            // (origType.changeShape) — the recorded gap, loud.
            return Err(format!(
                "StridedSliceConverter >4D arm (rank {rank}) is a recorded gap \
                 (convert_shape_to_4d.cpp:1868-1928); loc {loc_dbg:?}"
            ));
        }
        // the <4D arm (:1932-1970): append trailing 1-dims
        let mut new_input_shape = in_shape.clone();
        for _ in 0..(TARGET_TENSOR_DIM - rank) {
            new_input_shape.push(1);
            begins.push(0);
            ends.push(1);
            strides.push(1);
            begin_mask.push(0);
            end_mask.push(0);
            new_axis_mask.push(0);
            shrink_axis_mask.push(0);
            ellipsis_mask.push(0);
        }
        // inputReshape = createOrFold<IE::ReshapeOp>("reshape_in")
        let input_reshape = create_reshape_rw(rw, op, "reshape_in", input, new_input_shape);
        let elem = rw.ctx.value(input).ty.elem_type;
        let mem = rw.ctx.value(input).ty.mem_kind;
        // the intermediate output: the original output shape with the
        // same trailing 1s (the appended dim slices 0..1 of a size-1
        // dim; the extra masks are all-zero on this arm)
        let mut inter_shape: Vec<i64> = out_shape.clone();
        for _ in 0..(TARGET_TENSOR_DIM - rank) {
            inter_shape.push(1);
        }
        let ss = rw.create_before(
            op,
            ie::STRIDED_SLICE(),
            vec![input_reshape],
            vec![NdType::new(
                Shape(inter_shape),
                DimsOrder::from_num_dims(TARGET_TENSOR_DIM),
                elem,
                mem,
            )],
        );
        rw.ctx.op_mut(ss).loc = Some(ie::take_op_loc(rw.ctx, op, "as_strided_slice"));
        rw.ctx.set_attr(ss, "begins", Attribute::IntArray(begins));
        rw.ctx.set_attr(ss, "ends", Attribute::IntArray(ends));
        rw.ctx.set_attr(ss, "strides", Attribute::IntArray(strides));
        rw.ctx
            .set_attr(ss, "begin_mask", Attribute::IntArray(begin_mask));
        rw.ctx
            .set_attr(ss, "end_mask", Attribute::IntArray(end_mask));
        rw.ctx
            .set_attr(ss, "new_axis_mask", Attribute::IntArray(new_axis_mask));
        rw.ctx.set_attr(
            ss,
            "shrink_axis_mask",
            Attribute::IntArray(shrink_axis_mask),
        );
        rw.ctx
            .set_attr(ss, "ellipsis_mask", Attribute::IntArray(ellipsis_mask));
        let ss_out = rw.ctx.op(ss).results[0];
        // outReshape = Reshape("reshape_out", the original output shape)
        let out_reshape = create_reshape_rw(rw, op, "reshape_out", ss_out, out_shape);
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

/// RMSOpConverter (convert_shape_to_4d.cpp:1283-1336 +
/// alignRMSShapeTo4D :1299-1312): RMS reduces over the innermost dim,
/// so all outer dims merge into C/H as balanced as possible (the ≤4D
/// arm pads with leading 1s; the 5D+ arm needs getBalancedDimIndex,
/// :98-112). MILE-3 DSIE2: the fuse-rms-norm product (the rank-1
/// gamma) reaches it — the ≤4D arm.
pub struct RmsConverter;

fn align_rms_shape_to_4d(shape: &[i64]) -> Result<Vec<i64>, String> {
    const TARGET: usize = 4;
    let rank = shape.len();
    if rank <= TARGET {
        let mut new_shape = vec![1i64; TARGET - rank];
        new_shape.extend_from_slice(shape);
        return Ok(new_shape);
    }
    // getBalancedDimIndex (:98-112) over the outer dims
    let merge = &shape[..rank - 1];
    let (mut dim_h, mut dim_w): (i64, i64) = (1, 1);
    let (mut front, mut back) = (0usize, merge.len());
    while front < back {
        if dim_w < dim_h {
            back -= 1;
            dim_w *= merge[back];
        } else {
            dim_h *= merge[front];
            front += 1;
        }
    }
    let merged_c: i64 = merge[..front].iter().product();
    let merged_h: i64 = merge[front..].iter().product();
    Ok(vec![1, merged_c, merged_h, shape[rank - 1]])
}

impl ConversionPattern for RmsConverter {
    fn name(&self) -> &'static str {
        "ConvertShapeTo4DPass::RMSOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:1283-1336"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "RMS"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let input = rw.ctx.op(op).operands[0];
        let gamma = rw.ctx.op(op).operands[1];
        let in_shape: Vec<i64> = rw.ctx.value(input).ty.shape.raw().to_vec();
        let gamma_shape: Vec<i64> = rw.ctx.value(gamma).ty.shape.raw().to_vec();
        let new_in_shape = align_rms_shape_to_4d(&in_shape)?;
        let new_gamma_shape = align_rms_shape_to_4d(&gamma_shape)?;
        let in_reshape = create_reshape_rw(rw, op, "reshape_in", input, new_in_shape.clone());
        let gamma_reshape = create_reshape_rw(rw, op, "reshape_gamma", gamma, new_gamma_shape);
        // IE::RMSOp::create — the result type is the reshaped input's
        // (RMS keeps the input type).
        let out_ty = rw.ctx.value(in_reshape).ty.clone();
        let new_rms = rw.create_before(
            op,
            OpName::new("IE", "RMS"),
            vec![in_reshape, gamma_reshape],
            vec![out_ty],
        );
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_rms, &k, v);
        }
        let new_rms_out = rw.ctx.op(new_rms).results[0];
        let output_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let out_reshape = create_reshape_rw(rw, op, "reshape_out", new_rms_out, output_shape);
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

/// ConcatConverter (convert_shape_to_4d.cpp:2503-2624 +
/// reshapeInputWithMergeMap :492-505): the concat axis moves to dim 2
/// (or dim 1 on the extendOnH special form — axis 1, output C
/// 16-aligned, rank<=4); every input is reshaped through the merge
/// map [before-axis | axis | after-axis] and the output reshaped back.
/// MILE-3 DSIE2: the LLM graph's rank-2/3 Concats (the SDPA mask
/// chains) reach it at member 89.
// ---------------------------------------------------------------------------
// TileConverter (convert_shape_to_4d.cpp:1978-2019) +
// getAdjustedShapeForTile (:601-663) + alignTileShapeRepeatsTo4D
// (:574-596) — MILE-16: the embed/broadcast class's Tile (the SDPA-mask
// broadcast converted by convert-broadcast-to-tile) reaches the late
// convert-shape-to-4d; already-4D Tiles are LEGAL (isLegalTileOp :4614,
// legal iff getAdjustedShapeForTile has nothing to do).
// ---------------------------------------------------------------------------

/// :601-663 `getAdjustedShapeForTile` — the (newInShape, newRepeats)
/// pair aligning the Tile to 4D, or None when nothing to do (the legal
/// form). First the input/repeat ranks align to the output rank; then
/// <4D pads with leading 1s, >4D merges un-repeat dims.
fn get_adjusted_shape_for_tile(ctx: &IrContext, op: OpId) -> Option<(Vec<i64>, Vec<i64>)> {
    let input = ctx.op(op).operands[0];
    let mut input_shape: Vec<i64> = ctx.value(input).ty.shape.raw().to_vec();
    let mut repeat_values: Vec<i64> = ctx
        .get_attr(op, "repeats_value")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())?;
    let orig_in_rank = input_shape.len() as i64;
    let orig_out_rank = ctx.value(ctx.op(op).results[0]).ty.shape.rank() as i64;
    let repeat_rank = repeat_values.len() as i64;
    if orig_in_rank == TARGET_TENSOR_DIM as i64
        && orig_out_rank == TARGET_TENSOR_DIM as i64
        && repeat_rank == TARGET_TENSOR_DIM as i64
    {
        return None;
    }
    if orig_in_rank < orig_out_rank {
        let mut padded = vec![1i64; (orig_out_rank - orig_in_rank) as usize];
        padded.extend(input_shape.iter().copied());
        input_shape = padded;
    }
    if repeat_rank < orig_out_rank {
        let mut padded = vec![1i64; (orig_out_rank - repeat_rank) as usize];
        padded.extend(repeat_values.iter().copied());
        repeat_values = padded;
    }
    let mut new_inshape = input_shape.clone();
    let mut new_repeats = repeat_values.clone();
    if orig_out_rank == TARGET_TENSOR_DIM as i64 {
        Some((new_inshape, new_repeats))
    } else if orig_out_rank < TARGET_TENSOR_DIM as i64 {
        for _ in 0..(TARGET_TENSOR_DIM as i64 - orig_out_rank) {
            new_inshape.insert(0, 1);
            new_repeats.insert(0, 1);
        }
        Some((new_inshape, new_repeats))
    } else {
        // :630-648 — merge un-repeat dims (adjacent repeat==1 pairs);
        // the PAIR test reads the pre-merge repeatValues, the erases
        // index the merged vectors (i - mergeCnt)
        let mut merge_cnt: i64 = 0;
        for i in 0..(orig_out_rank - 1) as usize {
            if repeat_values[i] == 1 && repeat_values[i + 1] == 1 {
                let j = (i as i64 - merge_cnt) as usize;
                new_inshape[j + 1] *= new_inshape[j];
                new_inshape.remove(j);
                new_repeats.remove(j);
                merge_cnt += 1;
                if merge_cnt == orig_out_rank - TARGET_TENSOR_DIM as i64 {
                    break;
                }
            }
        }
        if new_inshape.len() == TARGET_TENSOR_DIM {
            return Some((new_inshape, new_repeats));
        }
        // :650-662 — the 5D special forms
        if orig_in_rank == 5 && orig_out_rank == 5 && repeat_rank == 5 {
            return None;
        }
        if new_inshape.len() == 5 && new_repeats.len() == 5 {
            return Some((new_inshape, new_repeats));
        }
        None
    }
}

/// :1981-2019 `TileConverter` — reshape_in to the adjusted input shape,
/// the re-typed Tile, reshape_out to the original output shape.
pub struct TileConverter;

impl ConversionPattern for TileConverter {
    fn name(&self) -> &'static str {
        "ConvertShapeTo4DPass::TileConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:1978-2019"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Tile"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let Some((adjusted_in_shape, adjusted_repeat_value)) =
            get_adjusted_shape_for_tile(rw.ctx, op)
        else {
            return Ok(false);
        };
        let input = rw.ctx.op(op).operands[0];
        let input_reshape =
            create_reshape_rw(rw, op, "reshape_in", input, adjusted_in_shape.clone());
        // IE::TileOp::create — the output type inferred: in × repeats
        let in_ty = rw.ctx.value(input_reshape).ty.clone();
        let out_shape: Vec<i64> = adjusted_in_shape
            .iter()
            .zip(adjusted_repeat_value.iter())
            .map(|(s, r)| s * r)
            .collect();
        let tile_ty = NdType::new(
            Shape(out_shape),
            DimsOrder::from_num_dims(adjusted_in_shape.len()),
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let tile = rw.create_before(
            op,
            OpName::new("IE", "Tile"),
            vec![input_reshape],
            vec![tile_ty],
        );
        rw.ctx.op_mut(tile).loc = rw.ctx.op(op).loc.clone();
        rw.ctx.set_attr(
            tile,
            "repeats_value",
            Attribute::IntArray(adjusted_repeat_value),
        );
        let tile_out = rw.ctx.op(tile).results[0];
        let output_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let out_reshape = create_reshape_rw(rw, op, "reshape_out", tile_out, output_shape);
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

pub struct ConcatConverter;

impl ConversionPattern for ConcatConverter {
    fn name(&self) -> &'static str {
        "ConvertShapeTo4DPass::ConcatConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:2503-2624"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let out_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        // getConcatAxesFromOffsets — exactly one concat axis
        let axes = ie::get_concat_axes(rw.ctx, op);
        if axes.len() != 1 {
            if std::env::var("TEMPURA_DEBUG").is_err()
                && std::env::var("ZEOLITE_DEBUG_CONCAT").is_err()
            {
                return Ok(false);
            }
            eprintln!(
                "ConcatConverter decline at '{}': axes {:?} out {:?} ins {:?}",
                rw.ctx.op(op).loc.clone().unwrap_or_default(),
                axes,
                out_shape,
                rw.ctx
                    .op(op)
                    .operands
                    .iter()
                    .map(|&v| rw.ctx.value(v).ty.shape.raw().to_vec())
                    .collect::<Vec<_>>()
            );
            return Ok(false);
        }
        let concat_axis = *axes.iter().next().unwrap() as usize;
        let shape_rank = out_shape.len();
        // extendOnH (:2553-2557): axis 1, N==1, C 16-aligned, rank<=4
        let elem = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        let alignment = nce_alignment(elem.bit_width());
        let extend_on_h = out_shape[0] == 1
            && concat_axis == 1
            && out_shape[concat_axis] % alignment == 0
            && shape_rank <= TARGET_TENSOR_DIM;
        // mergeMap (:2560-2563)
        let merge_map: MergeMap = vec![
            (0..concat_axis as i64).collect(),
            vec![concat_axis as i64],
            ((concat_axis as i64 + 1)..shape_rank as i64).collect(),
        ];
        // reshapeInputWithMergeMap (:492-505) per input
        let mut new_inputs: Vec<ValueId> = Vec::new();
        for (i, &input) in rw.ctx.op(op).operands.clone().iter().enumerate() {
            let mut in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
            align_shape_to_reference_shape_size(shape_rank, &mut in_shape, extend_on_h)
                .map_err(|e| e)?;
            let new_shape = align_shape_to_4d(&in_shape, &merge_map, extend_on_h);
            let loc = ie::take_op_loc(rw.ctx, op, &format!("reshape_in_{i}"));
            new_inputs.push(ie::create_or_fold_reshape(
                rw.ctx,
                crate::vpux::ir::InsertPos::Before(op),
                &loc,
                input,
                new_shape,
            ));
        }
        // the new concat (static_offsets form remapped; per_axis/axis
        // form re-axed) — the axis the merge map put at index 1 (H
        // extension) or 2
        let new_axis: usize = if extend_on_h { 1 } else { 2 };
        let in_ty = rw.ctx.value(new_inputs[0]).ty.clone();
        let mut new_out_shape = in_ty.shape.raw().to_vec();
        new_out_shape[new_axis] = new_inputs
            .iter()
            .map(|&v| rw.ctx.value(v).ty.shape.raw()[new_axis])
            .sum();
        let out_ty = NdType::new(
            Shape(new_out_shape),
            DimsOrder::from_num_dims(TARGET_TENSOR_DIM),
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let new_concat =
            rw.create_before(op, OpName::new("IE", "Concat"), new_inputs, vec![out_ty]);
        rw.ctx.op_mut(new_concat).loc = rw.ctx.op(op).loc.clone();
        match rw.ctx.get_attr(op, "static_offsets") {
            Some(Attribute::IntArray(flat)) => {
                // remapStaticOffsets (:2579-2591): each per-input offset
                // row's concat-axis component lands at dim 1 (extendOnH)
                // or 2; the substrate carries the rows concatenated flat.
                let n_inputs = rw.ctx.op(op).operands.len();
                let rows: Vec<Vec<i64>> = flat
                    .chunks(shape_rank)
                    .take(n_inputs)
                    .map(|row| {
                        let mut new_off = vec![0i64; TARGET_TENSOR_DIM];
                        new_off[new_axis] = row.get(concat_axis).copied().unwrap_or(0);
                        new_off
                    })
                    .collect();
                let new_flat: Vec<i64> = rows.concat();
                rw.ctx
                    .set_attr(new_concat, "static_offsets", Attribute::IntArray(new_flat));
            }
            _ => {
                rw.ctx.set_attr(
                    new_concat,
                    "per_axis",
                    Attribute::Int {
                        value: new_axis as i64,
                        width: 64,
                    },
                );
            }
        }
        let new_concat_out = rw.ctx.op(new_concat).results[0];
        let out_reshape = create_reshape_rw(rw, op, "reshape_out", new_concat_out, out_shape);
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

/// FakeQuantizeConverter (convert_shape_to_4d.cpp:938-995 +
/// extendInputShapeTo4D :448-480): the weights FQ the (j.14) A member
/// built reaches this pass 3-D; all five operands are reshaped through
/// the merge map (createOrFold — the const inputs fold the reshape
/// into their transform chains, the reference's own
/// `#const.Reshape<[1, 1536, 1, 128]>` product form), the new FQ
/// carries the levels/broadcast + the precise-scales attrs
/// (copyPreciseScalesZeroPoints :983), and the output is reshaped back
/// to the original rank (the consuming view ops compose it away
/// downstream — the reference's ouq dump consumes the 4-D FQ result
/// directly).
pub struct FakeQuantizeConverter;

impl ConversionPattern for FakeQuantizeConverter {
    fn name(&self) -> &'static str {
        "ConvertShapeTo4DPass::FakeQuantizeConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:938-995"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "FakeQuantize"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() != 5 {
            return Err(format!(
                "FakeQuantizeConverter: {} operands (expected 5)",
                operands.len()
            ));
        }
        // extendInputShapeTo4D (:448-480)
        let input_shape: Vec<i64> = rw.ctx.value(operands[0]).ty.shape.raw().to_vec();
        let ref_size = input_shape.len();
        let ref1_elem_shape = vec![1i64; ref_size];
        let mut in_low_shape = rw.ctx.value(operands[1]).ty.shape.raw().to_vec();
        let mut out_low_shape = rw.ctx.value(operands[3]).ty.shape.raw().to_vec();
        align_shape_to_reference_shape_size(ref_size, &mut in_low_shape, false)?;
        align_shape_to_reference_shape_size(ref_size, &mut out_low_shape, false)?;
        let merge_map: MergeMap = if in_low_shape == out_low_shape {
            get_dim_merge_map_with_2_inputs(&input_shape, &in_low_shape)?
        } else if ref1_elem_shape == in_low_shape {
            get_dim_merge_map_with_2_inputs(&input_shape, &out_low_shape)?
        } else if ref1_elem_shape == out_low_shape {
            get_dim_merge_map_with_2_inputs(&input_shape, &in_low_shape)?
        } else {
            get_dim_merge_map_with_3_inputs(&input_shape, &in_low_shape, &out_low_shape)?
        };
        // reshapeInputWithMergeMap (:492-505) over all five operands
        let mut new_operands = Vec::with_capacity(5);
        for (i, &v) in operands.iter().enumerate() {
            let name = match i {
                0 => "reshape_in",
                1 => "reshape_in_low",
                2 => "reshape_in_high",
                3 => "reshape_out_low",
                _ => "reshape_out_high",
            };
            let mut in_shape = rw.ctx.value(v).ty.shape.raw().to_vec();
            align_shape_to_reference_shape_size(ref_size, &mut in_shape, false)?;
            let new_shape = align_shape_to_4d(&in_shape, &merge_map, false);
            new_operands.push(create_reshape_rw(rw, op, name, v, new_shape));
        }
        // the new FQ (:978-982) — same attrs, the precise params copied
        let in_ty = rw.ctx.value(new_operands[0]).ty.clone();
        let mut out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        align_shape_to_reference_shape_size(ref_size, &mut out_shape, false)?;
        let new_out_shape = align_shape_to_4d(&out_shape, &merge_map, false);
        let out_ty = NdType::new(
            Shape(new_out_shape),
            DimsOrder::from_num_dims(TARGET_TENSOR_DIM),
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let new_fq = rw.create_before(
            op,
            OpName::new("IE", "FakeQuantize"),
            new_operands,
            vec![out_ty],
        );
        rw.ctx.op_mut(new_fq).loc = Some(ie::take_op_loc(rw.ctx, op, "fq_in"));
        for key in [
            "levels_or_low_fp_type",
            "auto_broadcast",
            "vpux.fq_precise_scales",
            "vpux.fq_precise_zero_points",
        ] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new_fq, key, a);
            }
        }
        // (:986-990) — the output reshape back to the original rank
        let orig_out_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let new_fq_out = rw.ctx.op(new_fq).results[0];
        let out_reshape = create_reshape_rw(rw, op, "reshape_out", new_fq_out, orig_out_shape);
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

/// BroadcastConverter (convert_shape_to_4d.cpp:3267-3309 +
/// IE::createBroadcast broadcast_utils.cpp:48-58): dim 0 is dropped
/// from both shapes (the input reshaped, the target shape re-consted),
/// the Broadcast re-created over the reduced ranks, the output
/// reshaped back. MILE-3 DSIE2: the decompose-attention K/V 5D head
/// broadcasts reach it at member 89.
pub struct BroadcastConverter;

impl ConversionPattern for BroadcastConverter {
    fn name(&self) -> &'static str {
        "ConvertShapeTo4DPass::BroadcastConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:3267-3309"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Broadcast"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let input = rw.ctx.op(op).operands[0];
        let in_shape: Vec<i64> = rw.ctx.value(input).ty.shape.raw().to_vec();
        let out_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        // (:3286-3292) — drop dim 0 from both shapes
        let new_input_shape: Vec<i64> = in_shape[1..].to_vec();
        let new_output_shape: Vec<i64> = out_shape[1..].to_vec();
        let input_reshape = create_reshape_rw(rw, op, "reshape_in", input, new_input_shape.clone());
        // IE::createBroadcast (:48-58) — the target-shape const +
        // BroadcastOp (createOrFold: the identity form folds to the
        // input when the shapes already match)
        let elem = rw.ctx.value(input).ty.elem_type;
        let broadcast_out = if new_input_shape == new_output_shape {
            input_reshape
        } else {
            let shape_ty = NdType::new(
                Shape(new_output_shape.clone()),
                DimsOrder::from_num_dims(new_output_shape.len()),
                ElemType::I64,
                MemoryKind::DDR,
            );
            let shape_bytes: Vec<u8> = new_output_shape
                .iter()
                .flat_map(|&d| d.to_le_bytes())
                .collect();
            let shape_const =
                rw.create_before(op, OpName::new("const", "Declare"), vec![], vec![shape_ty]);
            rw.ctx.op_mut(shape_const).loc = Some(ie::append_loc_str(
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                "shape",
            ));
            rw.ctx.set_attr(
                shape_const,
                "content_bytes",
                Attribute::Bytes(shape_bytes.into()),
            );
            let out_ty = NdType::new(
                Shape(new_output_shape.clone()),
                DimsOrder::from_num_dims(new_output_shape.len()),
                elem,
                rw.ctx.value(input).ty.mem_kind,
            );
            let mut operands = vec![input_reshape, rw.ctx.op(shape_const).results[0]];
            // the axes-mapping operand rides along when present
            if let Some(&am) = rw.ctx.op(op).operands.get(2) {
                operands.push(am);
            }
            let new_broadcast =
                rw.create_before(op, OpName::new("IE", "Broadcast"), operands, vec![out_ty]);
            rw.ctx.op_mut(new_broadcast).loc = rw.ctx.op(op).loc.clone();
            if let Some(m) = rw.ctx.get_attr(op, "mode").cloned() {
                rw.ctx.set_attr(new_broadcast, "mode", m);
            }
            rw.ctx.op(new_broadcast).results[0]
        };
        let out_reshape = create_reshape_rw(rw, op, "reshape_out", broadcast_out, out_shape);
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

/// SelectConverter (convert_shape_to_4d.cpp:3311-3427): each of the
/// three inputs is reshaped to its own 4D form (leading 1s, or a
/// leading-dim merge for 5D), the Select is re-created over them, and
/// the output is reshaped back. STAGE28-GQA: the mask Select
/// ([4,4]i8 cond + scalar f16 branches) reaches it.
pub struct SelectConverter;

impl ConversionPattern for SelectConverter {
    fn name(&self) -> &'static str {
        "ConvertShapeTo4DPass::SelectConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:3311-3427"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Select"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        // the to4DShape arm per input (:3340-3417): leading 1s up to 4D,
        // or the 5D leading-dim merge
        let to_4d = |shape: &[i64]| -> Result<Vec<i64>, String> {
            if shape.len() <= 4 {
                let mut out = vec![1i64; 4 - shape.len()];
                out.extend_from_slice(shape);
                Ok(out)
            } else if shape.len() == 5 {
                let mut out = shape.to_vec();
                out[0] *= out[1];
                out.remove(1);
                Ok(out)
            } else {
                Err(format!("Unimplemented {}D->4D convert", shape.len()))
            }
        };
        let (i1, i2, i3) = (
            rw.ctx.op(op).operands[0],
            rw.ctx.op(op).operands[1],
            rw.ctx.op(op).operands[2],
        );
        let new_shape1 = to_4d(rw.ctx.value(i1).ty.shape.raw())?;
        let new_shape2 = to_4d(rw.ctx.value(i2).ty.shape.raw())?;
        let new_shape3 = to_4d(rw.ctx.value(i3).ty.shape.raw())?;
        let in1 = create_reshape_rw(rw, op, "reshape_in1", i1, new_shape1);
        let in2 = create_reshape_rw(rw, op, "reshape_in2", i2, new_shape2);
        let in3 = create_reshape_rw(rw, op, "reshape_in3", i3, new_shape3);
        let out_shape4d = {
            let (a, b, c) = (
                to_4d(rw.ctx.value(i1).ty.shape.raw())?,
                to_4d(rw.ctx.value(i2).ty.shape.raw())?,
                to_4d(rw.ctx.value(i3).ty.shape.raw())?,
            );
            apply_perm_like(&a, &b, &c)
        };
        let elem = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        let new_select = rw.create_before(
            op,
            OpName::new("IE", "Select"),
            vec![in1, in2, in3],
            vec![NdType::new(
                Shape(out_shape4d),
                DimsOrder::from_num_dims(TARGET_TENSOR_DIM),
                elem,
                rw.ctx.value(rw.ctx.op(op).results[0]).ty.mem_kind,
            )],
        );
        // the auto_broadcast attr rides over from the original op
        if let Some(ab) = rw.ctx.get_attr(op, "auto_broadcast").cloned() {
            rw.ctx.set_attr(new_select, "auto_broadcast", ab);
        }
        let select_out = rw.ctx.op(new_select).results[0];
        let output_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let out_reshape = create_reshape_rw(rw, op, "reshape_out", select_out, output_shape);
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

/// The Select's 4D result shape: the reference clones the op with the
/// type converter's inferred result — the broadcast of the three 4D
/// inputs (NUMPY): per-dim max where any dim > 1.
fn apply_perm_like(s1: &[i64], s2: &[i64], s3: &[i64]) -> Vec<i64> {
    (0..4)
        .map(|i| {
            let mut d = 1;
            for s in [s1, s2, s3] {
                if s[i] > 1 {
                    d = d.max(s[i]);
                }
            }
            d
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The legality table (convert_shape_to_4d.cpp:4262-4817)
// ---------------------------------------------------------------------------

fn is_legal_op(ctx: &IrContext, op: OpId, conv: &TypeConverter) -> bool {
    // IE::hasDynamicTensors(op) || typeConverter.isLegal(op) (:4262-4264)
    let has_dynamic = |v: ValueId| ctx.value(v).ty.shape.is_dynamic();
    let od = ctx.op(op);
    let any_dynamic = od
        .operands
        .iter()
        .chain(od.results.iter())
        .any(|&v| has_dynamic(v));
    any_dynamic || conv.is_legal_op(ctx, op)
}

fn is_4d_legal_op(ctx: &IrContext, op: OpId, _conv: &TypeConverter) -> bool {
    // is4DLegalOp (:4447-4451)
    let in_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw();
    let out_dynamic = ctx.value(ctx.op(op).results[0]).ty.shape.is_dynamic();
    in_shape.len() == TARGET_TENSOR_DIM || out_dynamic
}

fn is_legal_fq_op(ctx: &IrContext, op: OpId, _conv: &TypeConverter) -> bool {
    // isLegalFqOp (:4292-4305). The FQ preserves shape (the in != out
    // arm is a verifier throw, not a decline — every FQ this pass sees
    // has equal input/output shapes); an unbounded shape above 4D
    // cannot reify its merge axes and is kept unchanged (:4300-4303);
    // otherwise legal iff the rank is already 4.
    let od = ctx.op(op);
    let in_shape = ctx.value(od.operands[0]).ty.shape.raw();
    let out_shape = ctx.value(od.results[0]).ty.shape.raw();
    let _ = out_shape;
    if in_shape.len() > TARGET_TENSOR_DIM
        && od
            .operands
            .iter()
            .any(|&v| ctx.value(v).ty.shape.is_dynamic())
    {
        return true;
    }
    in_shape.len() == TARGET_TENSOR_DIM
}

fn all_operands_are_4d(ctx: &IrContext, op: OpId) -> bool {
    // (:4307-4312)
    ctx.op(op)
        .operands
        .iter()
        .all(|&v| ctx.value(v).ty.shape.raw().len() == TARGET_TENSOR_DIM)
}

fn is_legal_eltwise_op(ctx: &IrContext, op: OpId, _conv: &TypeConverter) -> bool {
    // isLegalEltwiseOp (:4407-4445)
    if ctx.op(op).operands.len() < 2 {
        return true;
    }
    if all_operands_are_4d(ctx, op) {
        return true;
    }
    // isUnboundedAbove4D (:4314-4319) — dynamic-shape guard, static corpus.
    let in_shape1 = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    let in_shape2 = ctx.value(ctx.op(op).operands[1]).ty.shape.raw().to_vec();
    if ctx.value(ctx.op(op).operands[0]).ty.shape.is_dynamic()
        || ctx.value(ctx.op(op).operands[1]).ty.shape.is_dynamic()
    {
        return false;
    }
    let get_interleaved_region_count = |shape: &[i64]| -> usize {
        // (:4426-4434)
        let mut region_count = 1;
        for i in 0..shape.len() - 1 {
            if is_trivial_dim(shape[i]) != is_trivial_dim(shape[i + 1]) {
                region_count += 1;
            }
        }
        region_count
    };
    if in_shape1.len() > 4
        && (get_interleaved_region_count(&in_shape1) > 4
            || get_interleaved_region_count(&in_shape2) > 4)
    {
        return false;
    }
    if in_shape1.len() == in_shape2.len() {
        // failed(getDimMergeMapWith2Inputs(...)) -> legal (leave
        // unconverted to avoid a fatal error, :4441-4443)
        return get_dim_merge_map_with_2_inputs(&in_shape1, &in_shape2).is_err();
    }
    false
}

fn is_legal_softmax_op(ctx: &IrContext, op: OpId, conv: &TypeConverter) -> bool {
    // isLegalSoftMaxOp (:4453-4458): the 5D-vs-tile-count case needs
    // config::getTileExecutor (wave 5) — loud on reach.
    let rank = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().len();
    if rank == 5 {
        // is5DSoftmaxGroupBiggerThanTileCount (:2768-2782) — wave-5 gap
        false
    } else {
        is_4d_legal_op(ctx, op, conv)
    }
}

fn is_legal_transpose_op(ctx: &IrContext, op: OpId, _conv: &TypeConverter) -> bool {
    // isLegalTransposeOp (:4460-4470): the merged shape (the size-1-dropped
    // + adjacency-merged permutation target) at rank >= 4, an already-4D
    // input, or a dynamic input keep the op legal. STAGE28-GQA: the
    // merged-permutation computation (vpux::getMergedPermutationAndShape)
    // is now translated — the RoPE 5D transposes reach it.
    let in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    if in_ty.shape.is_dynamic() {
        return true;
    }
    if in_ty.shape.raw().len() == TARGET_TENSOR_DIM {
        return true;
    }
    let order = match ie::transpose_order(ctx, op) {
        Some(o) => o,
        None => return false,
    };
    let (merged_perm, merged_shape) =
        get_merged_permutation_and_shape(in_ty.shape.raw(), &order, TARGET_TENSOR_DIM);
    let _ = merged_perm;
    merged_shape.len() >= TARGET_TENSOR_DIM
}

fn is_legal_gather_op(ctx: &IrContext, op: OpId, force: bool, _conv: &TypeConverter) -> bool {
    // isLegalGatherOp (:4480-4510)
    let axis = ctx
        .get_attr(op, "axis")
        .and_then(|a| a.as_int())
        .unwrap_or(0) as usize;
    let in_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw();
    let are_dims_before_axis_one = in_shape.iter().take(axis).all(|&d| d == 1);
    if are_dims_before_axis_one && !force {
        return true;
    }
    let indices_shape = ctx.value(ctx.op(op).operands[1]).ty.shape.raw();
    let out_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw();
    in_shape.len() == TARGET_TENSOR_DIM
        && out_shape.len() == TARGET_TENSOR_DIM
        && indices_shape.len() == TARGET_TENSOR_DIM
}

fn is_legal_split_op(ctx: &IrContext, op: OpId, _conv: &TypeConverter) -> bool {
    // isLegalSplitOp (:4552-4574)
    if ctx.get_attr(op, "axis").and_then(|a| a.as_int()).is_none() {
        return true;
    }
    let in_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw();
    let in_shape_rank = in_shape.len();
    if in_shape_rank <= TARGET_TENSOR_DIM {
        return true;
    }
    let split_axis = ctx.get_attr(op, "axis").and_then(|a| a.as_int()).unwrap() as usize;
    let num_of_single_dim = in_shape
        .iter()
        .enumerate()
        .filter(|(idx, &d)| *idx != split_axis && d == 1)
        .count();
    (in_shape_rank - num_of_single_dim) > TARGET_TENSOR_DIM
}

fn is_legal_reduce_op(ctx: &IrContext, op: OpId, _conv: &TypeConverter) -> bool {
    // isLegalReduceOp (:1701-1712)
    let in_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    let out_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    if in_shape.len() == TARGET_TENSOR_DIM && out_shape.len() == TARGET_TENSOR_DIM {
        return true;
    }
    let axes: Vec<i64> = ctx
        .get_attr(op, "axes_value")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let (merged_input_shape, _) = get_merged_shape_and_axes(&in_shape, &axes);
    merged_input_shape.len() > TARGET_TENSOR_DIM
}

fn is_legal_broadcast_op(ctx: &IrContext, op: OpId, _conv: &TypeConverter) -> bool {
    // isLegalBroadcastOp (:4472-4478)
    let in_rank = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().len();
    let out_n = ctx
        .value(ctx.op(op).results[0])
        .ty
        .shape
        .raw()
        .first()
        .copied()
        .unwrap_or(0);
    let mode_bidirectional = ctx
        .get_attr(op, "mode")
        .map(|a| matches!(a, Attribute::Opaque(s) if s.contains("BIDIRECTIONAL")))
        .unwrap_or(false);
    !(mode_bidirectional && in_rank == 5 && out_n == 1)
}

/// A loud stub for the not-yet-transcribed special predicates: the op is
/// treated as illegal so the missing converter fails the partial
/// conversion naming the op (the no-silent-skip discipline).
fn untranslated_legality() -> LegalityFn {
    Box::new(|_ctx, _op, _conv| false)
}

/// The GenericConverter registration list — the ops whose converters are
/// the shared generic/2-input patterns (patterns.add<GenericConverter...>
/// :4821-4891). The bool is the 2-input path; Multiply additionally gets
/// the NCE channel move.
const GENERIC_CONVERTER_OPS: &[(&str, &str, bool)] = &[
    ("IE", "Clamp", false),
    ("IE", "Elu", false),
    ("IE", "SoftSign", false),
    ("IE", "ReLU", false),
    ("IE", "Sigmoid", false),
    ("IE", "HSwish", false),
    ("IE", "Swish", false),
    ("IE", "Mish", false),
    ("IE", "Tanh", false),
    ("IE", "Sin", false),
    ("IE", "Cos", false),
    ("IE", "Sqrt", false),
    ("IE", "Sinh", false),
    ("IE", "Cosh", false),
    ("IE", "Asinh", false),
    ("IE", "Acosh", false),
    ("IE", "Atanh", false),
    ("IE", "Exp", false),
    ("IE", "Gelu", false),
    ("IE", "Divide", true),
    ("IE", "Minimum", true),
    ("IE", "Maximum", true),
    ("IE", "Power", true),
    ("IE", "And", true),
    ("IE", "Equal", true),
    ("IE", "Less", true),
    ("IE", "LessEqual", true),
    ("IE", "NotEqual", true),
    ("IE", "Greater", true),
    ("IE", "GreaterEqual", true),
    ("IE", "IsInf", false),
    ("IE", "IsFinite", false),
    ("IE", "LogicalNot", false),
    ("IE", "LogicalOr", true),
    ("IE", "LogicalXor", true),
    ("IE", "BitwiseAnd", true),
    ("IE", "BitwiseOr", true),
    ("IE", "BitwiseXor", true),
    ("IE", "BitwiseNot", false),
    ("IE", "BitwiseRightShift", true),
    ("IE", "BitwiseLeftShift", true),
    ("IE", "Abs", false),
    ("IE", "Atan", false),
    ("IE", "Asin", false),
    ("IE", "Log", false),
    ("IE", "Acos", false),
    ("IE", "PRelu", false),
    ("IE", "Round", false),
    ("IE", "Convert", false),
    ("IE", "LeakyRelu", false),
    ("IE", "Floor", false),
    ("IE", "FloorMod", true),
    ("IE", "Mod", true),
    ("IE", "Add", true),
    ("IE", "Multiply", true),
    ("IE", "MatMul", true),
    ("IE", "Subtract", true),
    ("IE", "SquaredDifference", false),
    ("IE", "Erf", false),
    ("IE", "DynamicDequantize", false),
    ("IE", "DynamicQuantize", false),
    ("IE", "FakeConvert", false),
    ("IE", "Sign", false),
    ("IE", "SoftPlus", false),
    ("IE", "QuantizeCast", false),
    ("IE", "Quantize", false),
    ("IE", "Dequantize", false),
    ("IE", "RoPE", false),
    ("IE", "FlashSDPA", false),
];

impl Pass for ConvertShapeTo4DPass {
    fn name(&self) -> &'static str {
        "IE.convert-shape-to-4d"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_shape_to_4d.cpp:4200-4953 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let pass = "IE.convert-shape-to-4d";
        // safeRunOnFunc runs per function; the module walk covers the one
        // main func (func.func first — MLIR applyPartialConversion(func)
        // walks the func and its body).
        let block = module.module_block();
        let force_gather = self.force_convert_gather_to_4d;

        let converter = {
            let mut tc = TypeConverter::new(0, Box::new(convert_type_4d));
            tc.target_mat = Some(build_reshape_materializer("target"));
            tc.source_mat = Some(build_reshape_materializer("source"));
            tc
        };

        let mut target = ConversionTarget::new();
        // (:4698-4703)
        target.add_legal_dialect("const");
        target.add_legal_dialect("IE");
        target.add_legal_op(OpName::new("builtin", "module"));
        target.add_legal_op(OpName::new("func", "func"));
        target.add_legal_op(OpName::new("func", "return"));

        // The dynamic-legality table (:4704-4817). The shared predicates
        // are plain functions, boxed fresh per registration.
        for name in [
            "Clamp",
            "Elu",
            "SoftSign",
            "ReLU",
            "Sigmoid",
            "HSwish",
            "Swish",
            "Mish",
            "Tanh",
            "Sin",
            "Cos",
            "Sqrt",
            "Sinh",
            "Cosh",
            "Asinh",
            "Acosh",
            "Atanh",
            "Exp",
            "Sign",
            "SoftPlus",
            "FlashSDPA",
            "IsInf",
            "IsFinite",
            "LogicalNot",
            "BitwiseNot",
            "Abs",
            "Atan",
            "Asin",
            "Log",
            "Acos",
            "Round",
            "LeakyRelu",
            "Floor",
            "SquaredDifference",
            "Convert",
            "Concat",
            "Interpolate",
            "Erf",
            "DynamicDequantize",
            "DynamicQuantize",
            "Quantize",
            "Dequantize",
            "RoPE",
        ] {
            target.add_dynamic_op(OpName::new("IE", name), Box::new(is_legal_op));
        }
        target.add_dynamic_op(
            OpName::new("IE", "Gelu"),
            Box::new(|ctx, op, conv| conv.is_legal_op(ctx, op)),
        );
        for name in [
            "Divide",
            "Minimum",
            "Maximum",
            "Power",
            "And",
            "ScaleShift",
            "Equal",
            "NotEqual",
            "Less",
            "Select",
            "LessEqual",
            "Greater",
            "GreaterEqual",
            "LogicalOr",
            "LogicalXor",
            "BitwiseAnd",
            "BitwiseOr",
            "BitwiseXor",
            "BitwiseRightShift",
            "BitwiseLeftShift",
            "Add",
            "Multiply",
            "MatMul",
            "Subtract",
            "FloorMod",
            "Mod",
        ] {
            target.add_dynamic_op(OpName::new("IE", name), Box::new(is_legal_eltwise_op));
        }
        for name in [
            "TopK",
            "MVN6",
            "StridedSlice",
            "LogSoftmax",
            "RandomUniform",
            "GRUGates",
            "LSTMGates",
            "LSTMCell",
        ] {
            target.add_dynamic_op(OpName::new("IE", name), Box::new(is_4d_legal_op));
        }
        for name in ["LSTMSequence", "FakeConvert", "ReverseSequence", "RMS"] {
            target.add_dynamic_op(
                OpName::new("IE", name),
                Box::new(|ctx, op, _c| all_operands_are_4d(ctx, op)),
            );
        }
        // isLegalFqOp (:4292-4305) — without this entry the IE
        // dialect-level legality above keeps every FQ legal and the
        // FakeQuantizeConverter never runs (the weights FQs stay at
        // their imported rank instead of the 4-D form + the trailing
        // reshape the reference builds).
        target.add_dynamic_op(OpName::new("IE", "FakeQuantize"), Box::new(is_legal_fq_op));
        for name in [
            "ReduceL1",
            "ReduceL2",
            "ReduceLogicalAnd",
            "ReduceLogicalOr",
            "ReduceMax",
            "ReduceMean",
            "ReduceMin",
            "ReduceProd",
            "ReduceSum",
            "ReduceSquare",
        ] {
            target.add_dynamic_op(OpName::new("IE", name), Box::new(is_legal_reduce_op));
        }
        target.add_dynamic_op(OpName::new("IE", "SoftMax"), Box::new(is_legal_softmax_op));
        target.add_dynamic_op(
            OpName::new("IE", "Transpose"),
            Box::new(is_legal_transpose_op),
        );
        target.add_dynamic_op(
            OpName::new("IE", "Gather"),
            Box::new(move |ctx, op, conv| is_legal_gather_op(ctx, op, force_gather, conv)),
        );
        target.add_dynamic_op(OpName::new("IE", "Split"), Box::new(is_legal_split_op));
        target.add_dynamic_op(
            OpName::new("IE", "Broadcast"),
            Box::new(is_legal_broadcast_op),
        );
        // isLegalPadOp (:4670-4674): legal iff all operands are already
        // 4D OR the output shape is static (the PadOpConverter's dynamic
        // arm never sees static pads — the LFM mask-pad [1,1152]→[1,2303]
        // stays legal).
        target.add_dynamic_op(
            OpName::new("IE", "Pad"),
            Box::new(|ctx, op, _c| {
                all_operands_are_4d(ctx, op)
                    || !ctx.value(ctx.op(op).results[0]).ty.shape.is_dynamic()
            }),
        );
        // The special predicates not yet transcribed — loud (illegal =>
        // the missing converter fails naming the op).
        for name in [
            "PRelu",
            "QuantizeCast",
            "SDPA",
            "Attention",
            "AttentionDMA",
            "Roll",
            "Reverse",
            "NormalizeL2",
            "CumSum",
            "OneHot",
            "ScatterElementsUpdate",
            "GatherND",
            "GatherElements",
        ] {
            target.add_dynamic_op(OpName::new("IE", name), untranslated_legality());
        }
        // isLegalTileOp (:4614-4617) — legal iff getAdjustedShapeForTile
        // has nothing to do (MILE-16: the embed/broadcast Tile is 4D)
        target.add_dynamic_op(
            OpName::new("IE", "Tile"),
            Box::new(|ctx, op, _c| get_adjusted_shape_for_tile(ctx, op).is_none()),
        );
        let mut patterns: Vec<Box<dyn ConversionPattern>> = Vec::new();
        for (dialect, op, two_input) in GENERIC_CONVERTER_OPS {
            patterns.push(Box::new(GenericConverter {
                root: OpName::new(dialect, op),
                two_input: *two_input,
                nce_shape_move: *op == "Multiply",
            }));
        }
        patterns.push(Box::new(AttentionDmaConverter));
        patterns.push(Box::new(TransposeConverter));
        patterns.push(Box::new(StridedSliceConverter));
        patterns.push(Box::new(TileConverter));
        patterns.push(Box::new(SelectConverter));
        patterns.push(Box::new(RmsConverter));
        patterns.push(Box::new(ConcatConverter));
        patterns.push(Box::new(BroadcastConverter));
        patterns.push(Box::new(FakeQuantizeConverter));

        let mut driver = ConversionDriver::new(module, vec![converter]);
        driver
            .apply_partial_conversion(block, &target, patterns)
            .map_err(|e| PassError { pass, message: e })?;

        if self.enable_shape_verification {
            // (:4941-4952) — sets IE::SHAPE_VERIFICATION_ENABLED on the
            // module; consumed by the layout/VPU stages (wave 5+).
            module.set_attr(
                module.root_op,
                "IE.shape_verification_enabled",
                Attribute::Unit,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::OpBuilder;
    use crate::vpux::passes::PassContext;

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
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn matmul(
        ctx: &mut IrContext,
        body: crate::vpux::ir::BlockId,
        lhs: Vec<i64>,
        rhs: Vec<i64>,
    ) -> OpId {
        let (l, r) = {
            let mut b = OpBuilder::new(ctx);
            let l = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(lhs.clone())],
                body,
            );
            let r = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(rhs.clone())],
                body,
            );
            b.ctx().op_mut(l).loc = Some("lhs".into());
            b.ctx().op_mut(r).loc = Some("rhs".into());
            (l, r)
        };
        let (lv, rv) = (ctx.op(l).results[0], ctx.op(r).results[0]);
        let out: Vec<i64> = vec![lhs.iter().product::<i64>() / rhs[0].max(1), rhs[1].clone()];
        let mm = {
            let mut b = OpBuilder::new(ctx);
            let mm = b.create(
                OpName::new("IE", "MatMul"),
                vec![lv, rv],
                vec![f16(out)],
                body,
            );
            b.ctx().op_mut(mm).loc = Some("mm".into());
            mm
        };
        ctx.set_attr(mm, "transpose_a", Attribute::Bool(false));
        ctx.set_attr(mm, "transpose_b", Attribute::Bool(false));
        let mv = ctx.op(mm).results[0];
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        mm
    }

    #[test]
    fn matmul_2d_converts_with_target_materializations() {
        // The m4 corpus shape: MatMul([4,128], [128,8]) — the merge map is
        // [[0],[],[1]] (see ie_shape tests), so both operands reshape to
        // [1,4,1,128] / [1,128,1,8] with target casts before them, and the
        // output reshapes back to [4,8].
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        matmul(&mut ctx, body, vec![4, 128], vec![128, 8]);
        ConvertShapeTo4DPass::default()
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<&str> = ops.iter().map(|&o| ctx.op(o).name.op.as_str()).collect();
        // the target casts land right after their producers (the Adds);
        // the pattern's own reshapes sit before the converted MatMul.
        assert_eq!(
            names,
            vec![
                "Add", "Reshape", "Add", "Reshape", "Reshape", "Reshape", "MatMul", "Reshape",
                "return"
            ]
        );
        // shapes: the target casts ([1,1,4,128] / [1,1,128,8]), then
        // reshape_lhs [1,4,1,128], reshape_rhs [1,128,1,8], the 4D
        // matmul [1,4,1,8], reshape_out [4,8].
        let shapes: Vec<Vec<i64>> = ops
            .iter()
            .flat_map(|&o| {
                ctx.op(o)
                    .results
                    .iter()
                    .map(|&r| ctx.value(r).ty.shape.raw().to_vec())
            })
            .collect();
        assert_eq!(shapes[1], vec![1, 1, 4, 128]);
        assert_eq!(shapes[3], vec![1, 1, 128, 8]);
        assert_eq!(shapes[4], vec![1, 4, 1, 128]);
        assert_eq!(shapes[5], vec![1, 128, 1, 8]);
        assert_eq!(shapes[6], vec![1, 4, 1, 8]);
        assert_eq!(shapes[7], vec![4, 8]);
        // the return reads the output reshape
        let ret = ops[8];
        assert_eq!(ctx.op(ret).operands, vec![ctx.op(ops[7]).results[0]]);
    }

    #[test]
    fn same_shape_eltwise_reuses_producer_casts() {
        // Add([8,128],[8,128]) where operand0 already flows through a
        // producer's target cast: the Add contributes one new cast (the
        // other operand's chain reuses it) plus reshape_out — the
        // ConversionValueMapping reuse semantics.
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let mm = matmul(&mut ctx, body, vec![8, 128], vec![128, 128]);
        let mv = ctx.op(mm).results[0];
        let add = {
            let mut b = OpBuilder::new(&mut ctx);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![mv, mv],
                vec![f16(vec![8, 128])],
                body,
            );
            b.ctx().op_mut(add).loc = Some("add".into());
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
            add
        };
        let av = ctx.op(add).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![av], vec![], body);
        ConvertShapeTo4DPass::default()
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let new_reshapes: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name.op == "Reshape")
            .collect();
        // matmul: lhs/rhs target casts + lhs/rhs reshapes + out (5);
        // add: ONE new target cast (both operands are the same value
        // here, so a single cast serves both) + reshape_out (2).
        assert_eq!(new_reshapes.len(), 7, "5 (matmul) + 2 (add)");
    }

    #[test]
    fn rank4_rope_stays_but_cos_sin_get_casts() {
        // The zdec2 RoPE form: input [1,8,2,64] (already 4D — the clone
        // keeps it), cos/sin [8,32] block-arg-shaped operands get target
        // casts to [1,1,8,32].
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let rope = {
            let mut b = OpBuilder::new(&mut ctx);
            let inp = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 8, 2, 64])],
                body,
            );
            let cos = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![8, 32])],
                body,
            );
            let sin = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![8, 32])],
                body,
            );
            let (iv, cv, sv) = (
                b.ctx().op(inp).results[0],
                b.ctx().op(cos).results[0],
                b.ctx().op(sin).results[0],
            );
            let rope = b.create(
                OpName::new("IE", "RoPE"),
                vec![iv, cv, sv],
                vec![f16(vec![1, 8, 2, 64])],
                body,
            );
            b.ctx().op_mut(rope).loc = Some("rope".into());
            let rv = b.ctx().op(rope).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
            rope
        };
        let _ = rope;
        ConvertShapeTo4DPass::default()
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let reshapes: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name.op == "Reshape")
            .collect();
        assert_eq!(reshapes.len(), 2, "the cos/sin target casts");
        for &r in &reshapes {
            assert_eq!(
                ctx.value(ctx.op(r).results[0]).ty.shape.raw(),
                &[1, 1, 8, 32]
            );
        }
        // the RoPE clone keeps its 4D result and reads the casts
        let rope = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "RoPE")
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(rope).results[0]).ty.shape.raw(),
            &[1, 8, 2, 64]
        );
        let cos_cast = ctx.op(rope).operands[1];
        assert_eq!(ctx.value(cos_cast).ty.shape.raw(), &[1, 1, 8, 32]);
    }
}
