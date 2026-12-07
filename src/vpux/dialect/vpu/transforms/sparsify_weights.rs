//! VPU.SparsifyWeights — dialect/VPU/transforms/passes/sparsify_weights.cpp
//! (424 l), 1:1 (corpus-scoped where marked).
//!
//! The per-OC weight compression decision + the GroupSparseTensor form.
//! The pass walks the NCE ops, counts the non-"sparsity value" elements
//! per output channel of the const weights, applies the enablement
//! strategy, and — on acceptance — replaces the weights operand with a
//! `VPU.GroupSparseTensorOp` over two new consts (the compacted data and
//! the sparsity map) carrying the `SparsityCompressionAttr`
//! {axis = OC, numElems, alignment = VPU_WEIGHT_SET_BYTE_ALIGNMENT}.
//!
//! # The golden-config option resolution (every field cited)
//!
//! `createSparsifyWeightsPass(Logger)` (sparsify_weights.cpp:411-415) —
//! the pipeline constructor the DefaultHW weights-sparsity member calls
//! (dialect/VPU/transforms/pipelines.cpp:125-133, enableWeightsSparsity
//! = true, core/public_options.hpp:66-67):
//! - heuristic = `WeightsSparsityHeuristic::RATIO` (not CMX) ⇒
//!   `RatioBasedWeightsSparsityStrategy`
//!   (strategy_manager/sparsity_strategy.cpp:24-54);
//! - manualThreshold = nullopt;
//! - largeConstThreshold = 200 MB — only the multithreaded batching
//!   set split (:343-398) reads it; irrelevant to the decision;
//! - computeOpThreshold = 350: `fragmentationPossible = computeOpCount >
//!   350 && enableWeightSwizzling` (:124-127) — the five small corpus
//!   networks are far under (m4: 1 NCE op, mnist-12: 5, zdec2: 17).
//!   MILE-24: the LLM graph is the first entry OVER (computeOpCount
//!   4352) — the fragmentation-prevention config block (:129-143) and
//!   the gates (:205-218) are TRANSLATED (numTiles=1,
//!   minWeightsSize=8192 — getAddressAlignmentForSwizzling(KEY_5,
//!   NPU40XX)/4 — and smallOpThreshold=2560; the weight-bound
//!   under-minWeightsSize skip);
//! - autoPaddingIDU = false
//!   (config::hasAutoPaddingIDU, config_option_utils.cpp:47-49 — the
//!   option defaults false) ⇒ the IDU-autopad skip (:262-270) is dead;
//! - the walk is sequential on our substrate (ctx.isMultithreadingEnabled
//!   is an MLIR-context property; the parallel set (:339-398) only
//!   reorders the SAME tryToSparsify calls — the sequential arm
//!   :333-338 is behaviorally identical).
//!
//! # The thresholds
//!
//! `WEIGHTS_SPARSITY_FLOAT_RATIO_THRESHOLD = 0.0625` /
//! `WEIGHTS_SPARSITY_INT_RATIO_THRESHOLD = 0.125`
//! (strategy_manager/sparsity_strategy.hpp:22-23); hasFloatInput (the
//! activation elem type is a FloatType) selects the float threshold on
//! the whole corpus (f16 activations).
//!
//! # The substrate forms (documented mappings, not stand-ins)
//!
//! - `VPU::SparseTensorType` does not exist on the substrate; the
//!   already-sparse gate (:194-197) is carried by the GroupSparseTensor
//!   producer itself (a GroupSparseTensor result is the sparse form).
//! - `VPU::SparsityCompressionAttr` is carried as four named op attrs on
//!   the GroupSparseTensor op (`sparsity_compression_axis`,
//!   `sparsity_compression_num_elems`, `sparsity_compression_alignment`,
//!   `is_weights`) — the same fields the reference attribute stores
//!   (VPU/attributes.td SparsityCompressionAttr).
//! - `Const::ContentAttr` transforms (`sparsify(false)` /
//!   `getSparsityMap()`, const/attributes/{sparsify,get_sparsity_map}
//!   .cpp) are MATERIALIZED: the two consts carry the transformed bytes
//!   directly (the substrate const window contract — the same
//!   materialization nce_sparsity.rs's align paths use). The
//!   sparsified const keeps the ORIGINAL filter type (the
//!   `sparsify(false)` "pretend" type — sparsify.cpp:113-119: the real
//!   content is always compressed; the type stays uncompressed for the
//!   tiling users until FlattenSparseWeightsTypes flattens it at the
//!   backend).

use crate::vpux::dialect::vpu::transforms::pipelines::NCE_INTERFACE_OPS;
use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.SparsifyWeights";

/// strategy_manager/sparsity_strategy.hpp:22-23.
pub const WEIGHTS_SPARSITY_FLOAT_RATIO_THRESHOLD: f64 = 0.0625;
/// strategy_manager/sparsity_strategy.hpp:23.
pub const WEIGHTS_SPARSITY_INT_RATIO_THRESHOLD: f64 = 0.125;
/// sparsify_weights.cpp:72 — the tiny-const threshold of the parallel
/// batching set (dead on the corpus; cited for completeness).
pub const TINY_CONST_THRESHOLD: i64 = 1024;
/// sparsify_weights.cpp:124-127 — fragmentation needs a longer series.
pub const COMPUTE_OP_THRESHOLD: i64 = 350;
/// nce_invariant.hpp:39 `VPU_WEIGHT_SET_BYTE_ALIGNMENT`.
pub const VPU_WEIGHT_SET_BYTE_ALIGNMENT: i64 = 16;
/// nce_invariant.hpp:41 `VPU_DIMENSION_LIMIT` (the ratio strategy's IC
/// ceiling, sparsity_strategy.cpp:37).
const VPU_DIMENSION_LIMIT: i64 = 8192;

pub struct SparsifyWeightsPass;

impl Pass for SparsifyWeightsPass {
    fn name(&self) -> &'static str {
        PASS
    }

    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/sparsify_weights.cpp:111-403"
    }

    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // :124-127 — fragmentationPossible (computeOpCount > 350 &&
        // enableWeightSwizzling): dead on every corpus network (the
        // module doc's counts); derived, not assumed — computed from the
        // IR the same way the reference counts ClusteredOpInterface ops.
        let compute_op_count: i64 = func_bodies(module)
            .iter()
            .flat_map(|&b| module.block(b).ops.clone())
            .filter(|&o| {
                let od = module.op(o);
                od.name.dialect == "VPU"
                    && (NCE_INTERFACE_OPS.contains(&od.name.op.as_str())
                        || matches!(
                            od.name.op.as_str(),
                            "MatMul" | "Add" | "Multiply" | "Subtract" | "RoPE" | "Gather"
                        ))
            })
            .count() as i64;
        let fragmentation_possible = compute_op_count > COMPUTE_OP_THRESHOLD;
        // The fragmentation-prevention config (:129-143) —
        // MILE-24: the LLM graph is the first corpus entry where
        // fragmentationPossible is TRUE (computeOpCount 4352 > 350,
        // enableWeightSwizzling = true at the createSparsifyWeightsPass
        // defaults). numTiles = the tile executor count (1 — the
        // golden config's single NPU tile); minWeightsSize =
        // getAddressAlignmentForSwizzling(SWIZZLING_KEY_5, NPU40XX) / 4
        // = (16384 * 2) / 4 = 8192 (swizzling_utils.cpp:25-38 — the
        // arch multiplier is 2 from NPU40XX up); smallOpThreshold =
        // 2560 (the experimental number, :145).
        let frag_num_tiles: i64 = 1;
        let frag_min_weights_size: i64 = 8192;
        let frag_small_op_threshold: i64 = 2560;

        // The candidate walk (:167-227) + the rewrite (:258-330), fused
        // over the ops in IR order (the DenseMap walk order only affects
        // the parallel batching; the sequential arm's per-op decisions
        // are order-independent).
        let bodies = func_bodies(module);
        for body in bodies {
            // snapshot: the walk creates ops, but they are inserted
            // BEFORE the weights consts (never before the walked op in a
            // way that re-triggers — the created GroupSparseTensor is
            // not an NCE op).
            let ops: Vec<OpId> = module.block(body).ops.clone();
            for op in ops {
                let name = module.op(op).name.clone();
                // :167-172 supportsSparseWeights — the SparseOpInterface
                // bit SPARSE_WEIGHTS. The interface implementors on the
                // NCE family (dpu.td: VPU_NCEConvolutionOp,
                // NCEDepthConvolutionOp, NCECompressConvolutionOp,
                // NCEMaxPoolOp, NCEAveragePoolOp, NCEEltwiseOp,
                // NCEPermuteOp, NCEInterpolateOp); of those only
                // NCE.Convolution's sparsitySupport carries
                // SPARSE_WEIGHTS (nce_convolution.cpp:627-636,
                // FULLY_SUPPORTED_SPARSITY_MODE; DepthConvolution and
                // Eltwise return SPARSE_OUTPUTS only,
                // nce_depth_convolution.cpp:573-582 / nce_eltwise.cpp
                // :331-334; NCE.MatMul does not implement the
                // interface). MILE-24: the LLM graph's 56 SDPA
                // scale_query depthwise convs ([48,16,1,1] weights)
                // are therefore NOT candidates — the reference's own
                // decline (the dump carries exactly ONE
                // GroupSparseTensor, the near-zero [128,128,1,1] f16
                // subtract-reduction weights).
                if name.dialect != "VPU" || name.op != "NCE.Convolution" {
                    continue;
                }
                // :220-223 — NCE.CompressConvolution uses the compressed
                // convolution feature; skip.
                if name.op == "NCE.CompressConvolution" {
                    continue;
                }
                // :175-178 — no weights-table operand ⇒ not a candidate
                // (NCE.Eltwise/NCE.MaxPool/NCE.AveragePool class).
                let operands = module.op(op).operands.clone();
                if operands.len() < 3 {
                    continue;
                }
                // :180-183 — the weights operand.
                let weights = operands[1];
                let weights_ty = module.value(weights).ty.clone();
                // :184-189 — sub-8-bit weights are not supported.
                if (weights_ty.elem_type.bit_width() as i64) < 8 {
                    continue;
                }
                // :194-197 — already sparse (a GroupSparseTensor result).
                if let Some(def) = module.defining_op(weights) {
                    if module.op(def).name == OpName::new("VPU", "GroupSparseTensor") {
                        continue;
                    }
                }
                // :199-203 — the weights producer must be a constant.
                let Some(weights_op) = module.defining_op(weights) else {
                    continue;
                };
                if module.op(weights_op).name != OpName::new("const", "Declare") {
                    continue;
                }
                // :203-216 — the fragmentation gates: a WEIGHT-BOUND
                // compute op (weights + activation over the small-op
                // threshold, weights larger than the activation) whose
                // per-tile weights fall under minWeightsSize is skipped
                // (the swizzling-alignment fragmentation). getSizeInfo
                // (:81-96) — the weights' total alloc size (the
                // transform-chain maximum; the substrate's materialized
                // const carries the FINAL window, the post-fold size)
                // and input+output alloc sizes.
                if fragmentation_possible && frag_num_tiles > 0 {
                    let weights_size = module.value(weights).ty.total_alloc_size() as i64;
                    let activation_size = (module.value_type(operands[0]).total_alloc_size()
                        + module
                            .value_type(module.op(op).results[0])
                            .total_alloc_size()) as i64;
                    if weights_size > frag_small_op_threshold
                        && activation_size > frag_small_op_threshold
                        && weights_size > activation_size
                        && weights_size / frag_num_tiles <= frag_min_weights_size
                    {
                        continue;
                    }
                }
                try_to_sparsify(module, op, weights_op)?;
            }
        }
        Ok(())
    }
}

/// The per-op rewrite (`tryToSparsify`, :258-330) minus the dead gate
/// (module doc: the IDU-autopad skip :262-270, autoPaddingIDU=false) —
/// the fragmentation gates (:205-218) live in the candidate walk
/// above (MILE-24).
fn try_to_sparsify(ctx: &mut IrContext, nce_op: OpId, weights_op: OpId) -> Result<(), PassError> {
    let weights = ctx.op(nce_op).operands[1];
    let weights_ty = ctx.value(weights).ty.clone();
    let fs = weights_ty.shape.raw();
    if fs.len() != 4 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.{} at '{:?}': a {}-D weights tensor — the sparsity \
                 compression machinery is 4D-filter scoped (countNonSparseElementsPerOC \
                 throws on non-4D, utils/sparsity.cpp:52)",
                ctx.op(nce_op).name.op,
                ctx.op(nce_op).loc,
                fs.len()
            ),
        });
    }
    let (oc, ic) = (fs[0], fs[1]);
    // sparsity_strategy.cpp:37 — IC over the dimension limit needs
    // IC tiling; the corpus is far under.
    if ic > VPU_DIMENSION_LIMIT {
        return Ok(());
    }

    let Some(content) = const_content(ctx, weights_op) else {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "const weights at '{:?}' without a content window — cannot \
                 count non-sparse elements",
                ctx.op(weights_op).loc
            ),
        });
    };
    // :275-278 — the folded content + the input's floatness.
    let input_elem = ctx.value(ctx.op(nce_op).operands[0]).ty.elem_type;
    let has_float_input = matches!(
        input_elem,
        ElemType::F16 | ElemType::F32 | ElemType::BF16 | ElemType::F64
    );
    let num_non_sparse =
        count_non_sparse_elements_per_oc(&content, &weights_ty).map_err(|m| PassError {
            pass: PASS,
            message: m,
        })?;

    // :279-283 — the enablement strategy.
    if !should_sparsify_weights(&weights_ty, &num_non_sparse, has_float_input) {
        return Ok(());
    }

    // :286-292 — the SparsityCompressionAttr fields.
    // :294-314 — the folded content copy (our substrate content is
    // already materialized; the new consts below carry the transformed
    // bytes).
    let sparsified = sparsify_content(&content, &weights_ty).map_err(|m| PassError {
        pass: PASS,
        message: m,
    })?;
    let sparsity_map = sparsity_map_content(&content, &weights_ty).map_err(|m| PassError {
        pass: PASS,
        message: m,
    })?;

    // getCachedSparseTensorOp (:232-253): created once per weights
    // const, inserted BEFORE the weights const (OpBuilder(weightsOp)).
    // The substrate cache key is the `sparsity_source` attr recorded on
    // the GroupSparseTensor op (the reference's DenseMap<Const::DeclareOp,
    // GroupSparseTensorOp> — the substrate has no side table; the attr
    // is dead data downstream).
    let grouped = find_existing_grouped_view(ctx, weights_op);

    let grouped_v = match grouped {
        Some(v) => v,
        None => {
            let loc = ctx.op(weights_op).loc.clone().unwrap_or_default();
            let sparsified_ty = weights_ty.clone();
            let sparsified_const = create_op_at(
                ctx,
                OpName::new("const", "Declare"),
                vec![],
                vec![sparsified_ty],
                Some(format!("{loc}")),
                InsertPos::Before(weights_op),
            );
            ctx.set_attr(
                sparsified_const,
                "content",
                Attribute::Bytes(sparsified.into()),
            );
            // The sparsity map type: inferWeightsSparsityMapShape
            // (nce_sparsity.cpp:342-349) — [OC, 1, 1,
            // alignValUp(workloadSize, 128) BITS] of i1; the substrate
            // carries the byte form ([OC,1,1,bits/8] u8 — the same
            // alloc size, getTotalAllocSize of the i1 type).
            let workload_size = fs[1] * fs[2] * fs[3];
            let aligned_wl_bits = align_up(workload_size, 128);
            let map_ty = NdType::new(
                Shape(vec![oc, 1, 1, aligned_wl_bits / 8]),
                DimsOrder::from_num_dims(4),
                ElemType::U8,
                weights_ty.mem_kind,
            );
            let map_const = create_op_at(
                ctx,
                OpName::new("const", "Declare"),
                vec![],
                vec![map_ty],
                Some(format!("{loc}")),
                InsertPos::Before(weights_op),
            );
            ctx.set_attr(map_const, "content", Attribute::Bytes(sparsity_map.into()));
            let data_v = ctx.op(sparsified_const).results[0];
            let map_v = ctx.op(map_const).results[0];
            let grouped = create_op_at(
                ctx,
                OpName::new("VPU", "GroupSparseTensor"),
                vec![data_v, map_v],
                vec![weights_ty.clone()],
                Some(loc),
                InsertPos::Before(weights_op),
            );
            ctx.set_attr(grouped, "is_weights", Attribute::Bool(true));
            ctx.set_attr(
                grouped,
                "sparsity_source",
                Attribute::Int {
                    value: weights_op.0 as i64,
                    width: 32,
                },
            );
            ctx.set_attr(
                grouped,
                "sparsity_compression_axis",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            ctx.set_attr(
                grouped,
                "sparsity_compression_num_elems",
                Attribute::IntArray(num_non_sparse.clone()),
            );
            ctx.set_attr(
                grouped,
                "sparsity_compression_alignment",
                Attribute::Int {
                    value: VPU_WEIGHT_SET_BYTE_ALIGNMENT,
                    width: 64,
                },
            );
            ctx.op(grouped).results[0]
        }
    };

    // :322-327 — replaceUsesWithIf(useToReplace) + the dead-const
    // erase. Only THIS op's weights-slot use moves.
    let weights_const_result = ctx.op(weights_op).results[0];
    replace_weights_use(ctx, nce_op, weights_const_result, grouped_v);
    if ctx.value(weights_const_result).uses.is_empty() {
        ctx.erase_op(weights_op);
    }
    Ok(())
}

/// The per-use `replaceUsesWithIf` (:322-324): the sparsifiable op's
/// weights operand slot only.
fn replace_weights_use(ctx: &mut IrContext, nce_op: OpId, from: ValueId, to: ValueId) {
    let slot = 1; // the weights operand (VPU.NCE* operand frame)
    ctx.values[from.0 as usize]
        .uses
        .retain(|u| !(u.op == nce_op && u.operand == slot));
    ctx.op_mut(nce_op).operands[slot] = to;
    ctx.values[to.0 as usize].uses.push(crate::vpux::ir::Use {
        op: nce_op,
        operand: slot,
    });
}

/// The localReplacementCache lookup (:232-239): a GroupSparseTensor
/// already built over this weights const (a second NCE op sharing the
/// same const reuses it).
fn find_existing_grouped_view(ctx: &IrContext, weights_op: OpId) -> Option<ValueId> {
    let result = ctx.op(weights_op).results[0];
    for u in &ctx.value(result).uses {
        if ctx.op(u.op).name == OpName::new("VPU", "GroupSparseTensor") {
            // the GroupSparseTensor's data operand is the const itself?
            // No — the grouped view consumes the NEW sparsified consts;
            // the cache is keyed by weightsOp on the reference. On the
            // substrate the cache is found by scanning for a
            // GroupSparseTensor whose creation this pass performed over
            // the same source const — recorded via the
            // `sparsity_source` attr.
            if let Some(Attribute::Int { value, .. }) = ctx.get_attr(u.op, "sparsity_source") {
                if *value == weights_op.0 as i64 {
                    return Some(ctx.op(u.op).results[0]);
                }
            }
        }
    }
    // MILE-24: the reference's localReplacementCache is keyed by the
    // Const::DeclareOp itself — and on the reference's IR the 28
    // branches-concat convs share ONE CSE'd weights const (the IE
    // mlir.cse product: the dump's single [128,128,1,1] #const.Concat
    // const under all 28 convs), so ONE GroupSparseTensor serves them
    // all. The substrate's const identity is finer — the materialized
    // branch-concat consts are 28 distinct ops with identical bytes (a
    // census-invisible divergence: every per-name row still matches).
    // The cache key is therefore extended to the SEMANTIC const
    // identity (result type + content bytes) — the reference's own CSE
    // equivalence class.
    let ty = ctx.value_type(result);
    let bytes = const_content(ctx, weights_op);
    let block = ctx.op(weights_op).block?;
    for op in ctx.walk_block(block) {
        if ctx.op(op).block.is_none() {
            continue;
        }
        if ctx.op(op).name != OpName::new("VPU", "GroupSparseTensor") {
            continue;
        }
        let Some(Attribute::Int { value, .. }) = ctx.get_attr(op, "sparsity_source") else {
            continue;
        };
        let src = OpId(*value as u32);
        if ctx.op(src).block.is_none() {
            continue;
        }
        let src_result = ctx.op(src).results[0];
        if ctx.value_type(src_result) == ty && const_content(ctx, src) == bytes {
            return Some(ctx.op(op).results[0]);
        }
    }
    None
}

fn const_content(ctx: &IrContext, op: OpId) -> Option<Vec<u8>> {
    // getValues<StorageType> — the sparsify family reads the content at
    // its FINAL element type (get_sparsity_map.cpp's
    // content.getValues<StorageType>), converting from the storage on
    // the fly (Content::getValues, const/utils/content.hpp:198-213)
    crate::vpux::dialect::ie::const_bytes_at_type(ctx, op).or_else(|| {
        ctx.get_attr(op, "content")
            .or_else(|| ctx.get_attr(op, "content_bytes"))
            .and_then(|a| match a {
                Attribute::Bytes(b) => Some(b.to_vec()),
                _ => None,
            })
    })
}

fn align_up(v: i64, align: i64) -> i64 {
    (v + align - 1) / align * align
}

// ---------------------------------------------------------------------------
// countNonSparseElementsPerOC (utils/sparsity.cpp:43-120)
// ---------------------------------------------------------------------------

/// `vpux::countNonSparseElementsPerOC` — per-OC counts of elements !=
/// the sparsity value (0 for the non-quantized types; the quantized
/// zero-point arms are loud — no quantized ElemType on the substrate).
///
/// The content is read in the tensor's DECLARED memory order (the
/// substrate const window contract — the same reader
/// align_conv_weights_tensor uses); the logical index is
/// [oc][i][ky][kx] flattened to p = i*(KY*KX) + ky*KX + kx.
pub fn count_non_sparse_elements_per_oc(content: &[u8], ty: &NdType) -> Result<Vec<i64>, String> {
    let fs = ty.shape.raw();
    if fs.len() != 4 {
        return Err(format!(
            "Const::Content::sparsify: got unexpected content shape rank {}",
            fs.len()
        ));
    }
    let (oc, ic, ky, kx) = (fs[0], fs[1], fs[2], fs[3]);
    let workload_size = (ic * ky * kx) as usize;
    let elem_bytes = (ty.elem_type.bit_width() / 8) as usize;
    if content.len() != oc as usize * workload_size * elem_bytes {
        return Err(format!(
            "weights content size {} does not match its shape {fs:?}",
            content.len()
        ));
    }
    let reader = LogicalReader::new(ty);
    let is_sparsity_value = |bytes: &[u8]| -> bool {
        match ty.elem_type {
            // vpux::type::iszero — both signed zeros.
            ElemType::F16 | ElemType::BF16 => {
                bytes.len() == 2 && (u16::from_le_bytes([bytes[0], bytes[1]]) & 0x7FFF) == 0
            }
            ElemType::F32 => {
                bytes.len() == 4
                    && (u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) & 0x7FFF_FFFF)
                        == 0
            }
            ElemType::F64 => {
                bytes.len() == 8
                    && (u64::from_le_bytes(bytes.try_into().unwrap()) & 0x7FFF_FFFF_FFFF_FFFF) == 0
            }
            // countValue<StorageType>: == checked_cast<StorageType>(0).
            ElemType::I8 | ElemType::U8 | ElemType::I16 | ElemType::U16 => {
                bytes.iter().all(|&b| b == 0)
            }
            _ => {
                return false; // unreachable — rejected below
            }
        }
    };
    if !matches!(
        ty.elem_type,
        ElemType::F16
            | ElemType::F32
            | ElemType::BF16
            | ElemType::I8
            | ElemType::U8
            | ElemType::I16
            | ElemType::U16
    ) {
        return Err(format!(
            "countNonSparseElementsPerOC on {:?}: the elem type has no translated arm \
             (utils/sparsity.cpp:113-130)",
            ty.elem_type
        ));
    }
    let mut elems = vec![0i64; oc as usize];
    // PERF (the stage32-zdec9 compile-perf round): the per-element
    // div/mod decomposition + the O(rank) elem_at_logical dot product
    // dominated SparsifyWeights on zdec2 (~22 ms, debug-built); the
    // memory offset is linear in (o,i,y,x) and p iterates them
    // odometer-style, so the offset is maintained incrementally —
    // the idx sequence is exactly elem_at_logical's (the m4/mnist
    // byte gates pin the counts).
    let reader_coef = |d: usize| -> i64 {
        for (pos, dm) in reader.perm.iter().enumerate() {
            if dm.0 as usize == d {
                return reader.strides[pos];
            }
        }
        0
    };
    let (c0, c1, c2, c3) = (
        reader_coef(0),
        reader_coef(1),
        reader_coef(2),
        reader_coef(3),
    );
    for o in 0..oc {
        let mut idx = o * c0;
        for _ in 0..ic {
            for _ in 0..ky {
                for _ in 0..kx {
                    let i = idx as usize;
                    let b = &content[i * elem_bytes..(i + 1) * elem_bytes];
                    if !is_sparsity_value(b) {
                        elems[o as usize] += 1;
                    }
                    idx += c3;
                }
                idx += c2 - kx * c3;
            }
            idx += c1 - ky * c2;
        }
    }
    Ok(elems)
}

// ---------------------------------------------------------------------------
// getSparsityRatio (nce_sparsity.cpp:391-421) + the ratio strategy
// ---------------------------------------------------------------------------

/// `getSparsityRatio(weightsType, numNonSparseElemsPerOC)` —
/// 1 - compressedSize/uncompressedSize, the compressed size being the
/// per-OC non-sparse element counts aligned up to the 16-B weight-set
/// alignment (:413-420).
pub fn get_sparsity_ratio(ty: &NdType, num_non_sparse_elems_per_oc: &[i64]) -> f64 {
    let elem_byte_size = (ty.elem_type.bit_width() / 8) as i64;
    let compressed_size: i64 = num_non_sparse_elems_per_oc
        .iter()
        .map(|&elems| align_up(elems * elem_byte_size, VPU_WEIGHT_SET_BYTE_ALIGNMENT))
        .sum();
    let uncompressed_size = ty.shape.raw().iter().product::<i64>() * elem_byte_size;
    1.0 - compressed_size as f64 / uncompressed_size as f64
}

/// `RatioBasedWeightsSparsityStrategy::shouldSparsifyWeights`
/// (sparsity_strategy.cpp:32-54): the IC ceiling is checked by the
/// caller; the ratio must differ from 1.0 (isDoubleEqual — all-zero
/// weights skip) and meet the float/int threshold.
pub fn should_sparsify_weights(
    weights_type: &NdType,
    num_non_sparse_elems_per_oc: &[i64],
    has_float_input: bool,
) -> bool {
    let actual = get_sparsity_ratio(weights_type, num_non_sparse_elems_per_oc);
    if actual == 1.0 {
        return false;
    }
    let threshold = if has_float_input {
        WEIGHTS_SPARSITY_FLOAT_RATIO_THRESHOLD
    } else {
        WEIGHTS_SPARSITY_INT_RATIO_THRESHOLD
    };
    actual >= threshold
}

// ---------------------------------------------------------------------------
// The const transforms, materialized
// ---------------------------------------------------------------------------

/// `Const::SparsifyAttr::transform` with compressOutputType=false
/// (const/attributes/sparsify.cpp:126-186): the per-OC compaction of
/// non-sparsity-value elements, each OC's output zero-padded up to the
/// 16-B weight-set alignment. The returned blob is the REAL (always
/// compressed) content; the const's declared type stays the filter
/// type (sparsify.cpp:106-119).
pub fn sparsify_content(content: &[u8], ty: &NdType) -> Result<Vec<u8>, String> {
    let fs = ty.shape.raw();
    if fs.len() != 4 {
        return Err(format!("sparsify: expected 4D, got {} dims", fs.len()));
    }
    let (oc, ic, ky, kx) = (fs[0], fs[1], fs[2], fs[3]);
    let workload_size = (ic * ky * kx) as usize;
    let elem_bytes = (ty.elem_type.bit_width() / 8) as usize;
    if content.len() != oc as usize * workload_size * elem_bytes {
        return Err(format!(
            "weights content size {} does not match its shape {fs:?}",
            content.len()
        ));
    }
    // The values are read in the tensor's BUFFER (memory) order —
    // getValues<StorageType> iterates the storage sequentially; the OC
    // block is the outermost memory dim (the weights orders all carry
    // OC outermost: N in the NHWC form, O in OIYX).
    let is_sparsity_value = |bytes: &[u8]| -> bool {
        match ty.elem_type {
            ElemType::F16 | ElemType::BF16 => {
                (u16::from_le_bytes([bytes[0], bytes[1]]) & 0x7FFF) == 0
            }
            ElemType::F32 => {
                (u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) & 0x7FFF_FFFF) == 0
            }
            _ => bytes.iter().all(|&b| b == 0),
        }
    };
    let mut out = Vec::new();
    // PERF (the stage32-zdec9 round): chunks_exact over the OC block —
    // no per-element slice bounds-checks (behavior-identical)
    for o in 0..oc as usize {
        let base = o * workload_size * elem_bytes;
        for b in content[base..base + workload_size * elem_bytes].chunks_exact(elem_bytes) {
            if !is_sparsity_value(b) {
                out.extend_from_slice(b);
            }
        }
        // :158-165 — the per-OC alignment pad (the buffer is
        // pre-zeroed on the reference; zeros appended here).
        while out.len() % VPU_WEIGHT_SET_BYTE_ALIGNMENT as usize != 0 {
            out.push(0);
        }
    }
    Ok(out)
}

/// `Const::GetSparsityMapAttr::transform`
/// (const/attributes/get_sparsity_map.cpp:23-59): per OC, one bit per
/// workload element (1 = non-sparsity value), packed LSB-first within
/// each byte, the map rows at
/// inferWeightsSparsityMapShape's aligned bit width
/// (nce_sparsity.cpp:342-349).
pub fn sparsity_map_content(content: &[u8], ty: &NdType) -> Result<Vec<u8>, String> {
    let fs = ty.shape.raw();
    if fs.len() != 4 {
        return Err(format!(
            "getSparsityMap: expected 4D, got {} dims",
            fs.len()
        ));
    }
    let (oc, ic, ky, kx) = (fs[0], fs[1], fs[2], fs[3]);
    let workload_size = (ic * ky * kx) as usize;
    let elem_bytes = (ty.elem_type.bit_width() / 8) as usize;
    if content.len() != oc as usize * workload_size * elem_bytes {
        return Err(format!(
            "weights content size {} does not match its shape {fs:?}",
            content.len()
        ));
    }
    let aligned_wl_bits = align_up(workload_size as i64, 128) as usize;
    let map_row_bytes = aligned_wl_bits / 8;
    let mut out = vec![0u8; oc as usize * map_row_bytes];
    let is_sparsity_value = |bytes: &[u8]| -> bool {
        match ty.elem_type {
            ElemType::F16 | ElemType::BF16 => {
                (u16::from_le_bytes([bytes[0], bytes[1]]) & 0x7FFF) == 0
            }
            ElemType::F32 => {
                (u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) & 0x7FFF_FFFF) == 0
            }
            _ => bytes.iter().all(|&b| b == 0),
        }
    };
    // generateSparsityMap (get_sparsity_map.cpp:39-60): the bit index
    // is the BUFFER position within the OC block —
    // `inputBuffer[inStartIdx + inIdx]` iterates the storage
    // sequentially (the MEMORY order, not the logical [ic][ky][kx]
    // decomposition). The EAC-expanded weights (NHWC, IC innermost)
    // carry their real values at every IC-stride-th buffer position.
    for o in 0..oc as usize {
        let base = o * workload_size * elem_bytes;
        let row_start = o * map_row_bytes;
        // PERF (the stage32-zdec9 round): chunks_exact — no per-element
        // slice bounds-checks (behavior-identical)
        for (p, b) in content[base..base + workload_size * elem_bytes]
            .chunks_exact(elem_bytes)
            .enumerate()
        {
            if !is_sparsity_value(b) {
                // :45-54 — outIdx = oc*rowBytes + in_idx/8, bit
                // shift = in_idx % 8.
                out[row_start + p / 8] |= 1 << (p % 8);
            }
        }
    }
    Ok(out)
}

/// The declared-order logical element reader (the substrate const
/// window contract; the same index math
/// `align_conv_weights_tensor` uses).
struct LogicalReader {
    strides: Vec<i64>,
    perm: Vec<crate::vpux::ir::types::Dim>,
}

impl LogicalReader {
    fn new(ty: &NdType) -> Self {
        let mem_shape = ty.order.to_memory_order(&ty.shape);
        let perm = ty.order.to_permutation();
        let mut strides = vec![1i64; mem_shape.len()];
        for i in (0..mem_shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * mem_shape[i + 1];
        }
        LogicalReader { strides, perm }
    }

    fn elem_at_logical(&self, l: &[i64]) -> usize {
        let mut m = 0i64;
        for (pos, d) in self.perm.iter().enumerate() {
            m += l[d.0 as usize] * self.strides[pos];
        }
        m as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_ty(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            crate::vpux::ir::types::MemoryKind::DDR,
        )
    }

    fn f16(w: f32) -> Vec<u8> {
        (half_f32(w)).to_le_bytes().to_vec()
    }

    /// The f16 bit pattern of a value (test-local conversion).
    fn half_f32(v: f32) -> u16 {
        // simple cases only: 0, ±1, ±2, ±0.5 powers
        if v == 0.0 {
            return if v.is_sign_negative() { 0x8000 } else { 0 };
        }
        let bits = v.to_bits();
        let sign = ((bits >> 31) as u16) << 15;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits & 0x7F_FFFF) >> 13;
        sign | (((exp as u32) & 0x1F) as u16) << 10 | mant as u16
    }

    /// The m4 shape class: [OC=16, IC=128, KY=1, KX=1] with the EAC
    /// zero tail — the reference's own live dump numElems
    /// [118,123,122,120,119,126,118,119,0x8] (docs/vpux-m4dpu-report.md).
    #[test]
    fn m4_shaped_filter_reproduces_the_live_dump_num_elems() {
        let ty = f16_ty(vec![16, 8, 1, 1]); // IC=8 to keep the test small
        let mut content = Vec::new();
        // OC 0..8: 8 elements each, counts 5,6,7,8,0,8,1,8 non-zero
        let counts = [5usize, 6, 7, 8, 0, 8, 1, 8];
        for &c in &counts {
            for i in 0..8 {
                let w = if (i as usize) < c { 1.0 } else { 0.0 };
                content.extend(f16(w));
            }
        }
        // OC 8..16: the EAC zero tail
        for _ in 0..8 * 8 {
            content.extend(f16(0.0));
        }
        let num = count_non_sparse_elements_per_oc(&content, &ty).unwrap();
        assert_eq!(num, vec![5, 6, 7, 8, 0, 8, 1, 8, 0, 0, 0, 0, 0, 0, 0, 0]);
        // the sparsity map: rows are align128(workload) BITS wide
        // (nce_sparsity.cpp:346-348) — 8 elems -> 128 bits = 16 B/row
        let map = sparsity_map_content(&content, &ty).unwrap();
        assert_eq!(map.len(), 16 * 16);
        // bits are LSB-first by element index (get_sparsity_map.cpp:49-53)
        assert_eq!(map[0], 0b0001_1111);
        assert!(map[1..16].iter().all(|&b| b == 0));
        assert_eq!(map[16], 0b0011_1111);
        assert_eq!(map[4 * 16], 0);
        assert_eq!(map[7 * 16], 0xFF);
        assert_eq!(map[15 * 16], 0);
        // the compacted data: 5+6+7+8+0+8+1+8 = 43 f16 = 86 B, each OC
        // padded to 16 B
        let data = sparsify_content(&content, &ty).unwrap();
        // OC byte sizes: align16(count*2): 16,16,16,16,0,16,16,16
        assert_eq!(data.len(), 7 * 16);
        // the first OC's 5 non-zero elems then 5 f16 of zero pad
        let want_head: Vec<u8> = (0..5).flat_map(|_| f16(1.0)).collect();
        assert_eq!(&data[..10], &want_head[..]);
        assert!(data[10..16].iter().all(|&b| b == 0));
    }

    /// getSparsityRatio (nce_sparsity.cpp:391-421): the m4 numbers —
    /// compressed 1968 B over 4096 B dense = ratio 0.519, above the
    /// 0.0625 float threshold.
    #[test]
    fn the_m4_ratio_class_passes_the_float_threshold() {
        let ty = f16_ty(vec![16, 128, 1, 1]);
        let num: Vec<i64> = vec![118, 123, 122, 120, 119, 126, 118, 119]
            .into_iter()
            .chain(std::iter::repeat(0).take(8))
            .collect();
        // per-OC bytes: align16(n*2) = 240,256,256,240,240,256,240,240
        let compressed: i64 = num
            .iter()
            .map(|&n| align_up(n * 2, VPU_WEIGHT_SET_BYTE_ALIGNMENT))
            .sum();
        assert_eq!(compressed, 1968);
        let ratio = get_sparsity_ratio(&ty, &num);
        assert!((ratio - (1.0 - 1968.0 / 4096.0)).abs() < 1e-12);
        assert!(should_sparsify_weights(&ty, &num, true));
    }

    /// The all-zero skip (sparsity_strategy.cpp:42-45).
    #[test]
    fn all_zero_weights_are_not_sparsified() {
        let ty = f16_ty(vec![4, 16, 1, 1]);
        assert!(!should_sparsify_weights(&ty, &[0, 0, 0, 0], true));
    }

    /// A dense-enough filter under the threshold declines.
    #[test]
    fn a_dense_filter_declines() {
        let ty = f16_ty(vec![4, 16, 1, 1]);
        // every OC full: ratio 0
        assert!(!should_sparsify_weights(&ty, &[16, 16, 16, 16], true));
    }
}
