//! VPU.EnsureNCEOpsSizeRequirements — dialect/VPU/transforms/passes/
//! ensure_nce_ops_size_requirements.cpp (1083 l), 1:1 (corpus-scoped
//! where marked).
//!
//! The NCE size-alignment enforcement: two `applyPartialConversion`
//! rounds — the IC legality (EnsureConvICRequirements:
//! `inputShape[C] <= computeMaxPipelinableIC`) and the output
//! ensurance (EnsureNCEOpSizeRequirements: every input/output dim
//! within the per-dim thresholds, `VPU_DIMENSION_LIMIT` by default;
//! an over-limit op is TILED by applyTileStrategy — the tiling band,
//! MILE-24: the LLM graph is the first corpus entry where it FIRES).
//!
//! # The tiling band (MILE-24, the LLM firing forms)
//!
//! The reference's member-14 products on the DeepSeek genai graph
//! (dump-pinned: ds23-ense1-entry.ir section 2, the state entering
//! the second EnsureNCEOpsSizeRequirements — 17966 ops):
//! - **336 FFN convs with OC = 17920** (the gate+up fused
//!   `MatMulconcat` convs, 12 per layer x 28 — the IE int4 K-split
//!   left them IC-split into 128-channel chunks): tiled 3-ways over
//!   C into [5984, 5984, 5952] — `fillDividedTiles` with
//!   alignment[C] = 16 (NCEInvariant::getAlignment(f16)):
//!   alignValUp(divUp(17920,3),16) = 5984, the remainder
//!   17920 - 2*5984 = 5952; 2 tiles do not pass (8960 > 8192), so
//!   the `while (!isSupportedTileSize(...))` search stops at 3.
//! - **the lm_head conv with OC = 151936** and its NCE.Eltwise
//!   consumer: both tiled 19-ways over C into [8000 x 18, 7936]
//!   (alignValUp(divUp(151936,19),16) = 8000; 18 tiles give
//!   8448 > 8192). The conv's tiles are re-concatenated by
//!   applyTileStrategy's ConcatOp; the Eltwise tiles slice BOTH its
//!   operands per tile (the conv's Concat output + the activation
//!   input).
//! - The operand tiles: the activation input is FULL for every tile
//!   (C-out tiling never splits the conv input — backInferConvTile),
//!   so makeTile passes it through; the weights / weights-table
//!   operands get VPU.Slice tiles (the const halves fold into
//!   `#const.SubView` const.Declares at the next canonicalizer —
//!   VPU::SliceOp::fold, slice.cpp:149-161 — the same class as the
//!   IE twin).
//! - The Concat the tiling creates over each tiled op's results is
//!   absorbed downstream: the FFN tiles' Concat feeds the
//!   pre-existing 12-way layer Concat (flattened by the ConcatOp
//!   canonicalization FuseConcatsWithDifferentAxes at the band's
//!   canonicalizer slot), and the lm_head conv's Concat dies at
//!   OptimizeConcat#1's EliminateConcat (its only users are the
//!   Eltwise's operand slices, each exactly covering one tile).
//!
//! # The corpus no-op (dump-derived, live evidence)
//!
//! `scripts/vpux-refdump.sh` at BOTH occurrences (the dialect
//! pipelines.cpp:130-133 member and the NPU40XX incremental :36-40
//! member), BEFORE/AFTER:
//! - **mnist-12** — byte-identical IR at both occurrences (the 3
//!   NCE.Convolution ICs 16/16/256 and the 2 NCE.MaxPool shapes all
//!   pass the legality checks).
//! - **zdec2** — byte-identical IR at both occurrences (17
//!   NCE.Convolution with IC ≤ 256, 4 NCE.Eltwise, dims ≤ 128).
//!
//! The legality derivation on the 40XX golden config:
//! - `computeMaxPipelinableIC` (:351-433) returns
//!   `VPU_DIMENSION_LIMIT` unless
//!   `isPipelineAwareConvSplitOverICSupported` — and that helper
//!   (VPU/IR/attributes.cpp:582-594) is TRUE only on NPU5010/NPU6010
//!   platforms. On NPU40XX the pipelining-aware threshold never
//!   applies: **maxTileIC = 8192** for every conv.
//! - `getAlignmentFromConcatSlicePattern` (:146-200) requires the
//!   weights chain `Slice ← PermuteCast ← AffineReshape ← Concat` —
//!   no corpus weights carry a Slice (const.Declare producers).
//! - `getAlignmentFromDynamicDequantize` (:80-139) requires a
//!   DynamicDequantize producer — none on the corpus, and
//!   `enableSplitChannelForDynamicDequantize` is false at BOTH pinned
//!   call sites anyway.
//! - The output-ensurance thresholds: `numClusters = 1` (the oracle
//!   device descriptor) kills the SOK extension (:280-282, :873-876 —
//!   `hasSplitOverKernelStrategy` is false anyway: no op carries a
//!   multiClusterStrategy attr while MultiClusterStrategyAssignment
//!   is a 1-tile no-op); the per-channel ops (NCE.MaxPool) erase C
//!   from the wrong-dims check (:923-928); skipConvOC/skipEltwiseOC
//!   are SKIP_NONE at both call sites (the OC limit is enforced).
//! - `enableDequantWeightEnsuranceBeforeStrategy`: true at the
//!   dialect call site (:130-133), false at the NPU40XX one (:36-40)
//!   — no VPU.Dequantize producer exists on the corpus either way.
//! - The third pattern (`SplitMemPermuteAndDynamicDequantizeOp`)
//!   never runs: `enableSplitChannelForDynamicDequantize` is false at
//!   both call sites (:981-983).

use crate::vpux::dialect::vpu::transforms::pipelines::NCE_INTERFACE_OPS;
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.EnsureNCEOpsSizeRequirements";

/// nce_invariant.hpp:41 — `VPU::NCEInvariant::VPU_DIMENSION_LIMIT`.
const VPU_DIMENSION_LIMIT: i64 = 8192;

fn is_nce_op(name: &OpName) -> bool {
    name.dialect == "VPU" && NCE_INTERFACE_OPS.contains(&name.op.as_str())
}

/// nce_invariant.hpp:162-169 `getActChannelDim(rank)` —
/// `isGroupedRank(rank) ? DimsGroups5D::Act::C : Dims4D::Act::C`: C=1
/// for the 4D activation layout (Dims4D::Act is NCHW: N=0, C=1, H=2,
/// W=3), C=2 for the grouped 5D form (DimsGroups5D::Act is GNCHW:
/// G=0, N=1, C=2, H=3, W=4 — the AFOL-balanced NCE.MatMul activations
/// carry it, mile-23). Any other rank has no reference form (loud).
fn act_channel_dim(rank: usize) -> Result<usize, PassError> {
    match rank {
        4 => Ok(1),
        5 => Ok(2),
        _ => Err(PassError {
            pass: PASS,
            message: format!(
                "a {rank}-D NCE activation — no reference channel-dim \
                 derivation (nce_invariant.hpp:167-169 getActChannelDim \
                 covers only the 4D and grouped-5D activation ranks)"
            ),
        }),
    }
}

/// `computeMaxPipelinableIC` (:351-433) — on NPU40XX the
/// pipeline-aware threshold is OFF
/// (`isPipelineAwareConvSplitOverICSupported` is NPU5010/NPU6010-only,
/// VPU/IR/attributes.cpp:582-594), so the threshold is the hardware
/// limit; the CMX pipelining arithmetic never runs (cited for the day
/// a 50XX/60XX target lands).
fn compute_max_pipelinable_ic() -> i64 {
    VPU_DIMENSION_LIMIT
}

/// `getDimsOverKHWLimit` (:43-52) — the dims over their thresholds.
fn dims_over_limit(shape: &[i64], thresholds: &[i64]) -> Vec<usize> {
    shape
        .iter()
        .zip(thresholds.iter())
        .enumerate()
        .filter(|(_, (&d, &t))| d > t)
        .map(|(i, _)| i)
        .collect()
}

/// `divideTileSizeAndInterval` (core/tiling.cpp:88-148) — the tile
/// size walk for one dim: with an alignment > 1 the first
/// `divisor-1` tiles carry `alignValUp(divUp(shape, div), align)`
/// and the last the remainder (admittedly unaligned); without one the
/// remainder distributes over the FIRST tiles (ceil for the first
/// `shape % div`, floor for the rest).
fn divide_tile_size_and_interval(
    shape_val: i64,
    divisor: i64,
    alignment: i64,
) -> Option<(i64, i64, usize)> {
    if divisor < 1 {
        return None;
    }
    if alignment > 1 {
        let tile_size = (shape_val + divisor - 1) / divisor;
        let tile_size = (tile_size + alignment - 1) / alignment * alignment;
        let remainder = shape_val - tile_size * (divisor - 1);
        if remainder <= 0 {
            return None;
        }
        Some((tile_size, remainder, (divisor - 1) as usize))
    } else {
        let mut tile_size = shape_val / divisor;
        let mut remainder = shape_val % divisor;
        let interval;
        if remainder != 0 {
            interval = remainder as usize;
            remainder = tile_size;
            tile_size += 1;
        } else {
            interval = divisor as usize;
        }
        Some((tile_size, remainder, interval))
    }
}

/// One output tile (core/tiling.cpp TileInfo): shape, offsets, and
/// the per-dim tile count.
#[derive(Clone, Debug)]
pub(crate) struct TileInfo {
    pub(crate) shape: Vec<i64>,
    pub(crate) offsets: Vec<i64>,
    pub(crate) axis: Vec<i64>,
}

/// `divideTiles` (core/tiling.cpp:164-246) — the per-dim recursion.
/// `unrollSpatialFirst = false` (the EnsureNCEOpSizeRequirements call
/// passes isSpatialFirstNestedTiling's value; a C-only divisor set
/// makes the order moot — cited for the general form).
fn divide_tiles(
    out: &mut Vec<TileInfo>,
    divisors: &[i64],
    shape: &[i64],
    alignment: &[i64],
    dim_index: usize,
    ongoing: &mut TileInfo,
) -> bool {
    let (tile_size, remainder, interval) = match divide_tile_size_and_interval(
        shape[dim_index],
        divisors[dim_index],
        alignment[dim_index],
    ) {
        Some(t) => t,
        None => return false,
    };
    let total = divisors[dim_index];
    let mut offset = 0i64;
    for tile_index in 0..total {
        let tile_shape = if (tile_index as usize) < interval {
            tile_size
        } else {
            remainder
        };
        ongoing.shape[dim_index] = tile_shape;
        ongoing.offsets[dim_index] = offset;
        ongoing.axis[dim_index] = total;
        offset += tile_shape;
        if dim_index + 1 == divisors.len() {
            out.push(ongoing.clone());
        } else if !divide_tiles(out, divisors, shape, alignment, dim_index + 1, ongoing) {
            return false;
        }
    }
    true
}

/// `fillDividedTiles` (core/tiling.cpp:269-310).
pub(crate) fn fill_divided_tiles(
    divisors: &[i64],
    shape: &[i64],
    alignment: &[i64],
) -> Option<Vec<TileInfo>> {
    let mut tiles = Vec::new();
    let mut ongoing = TileInfo {
        shape: vec![0; shape.len()],
        offsets: vec![0; shape.len()],
        axis: vec![1; shape.len()],
    };
    if divide_tiles(&mut tiles, divisors, shape, alignment, 0, &mut ongoing) {
        Some(tiles)
    } else {
        None
    }
}

/// `NCEInvariant::getAlignment(elemType)` (nce_invariant.cpp:135-138):
/// `max(128 / elemSizeBits, 16)` — 16 for every >= 8-bit element type.
fn nce_alignment(elem_bits: u32) -> i64 {
    std::cmp::max(128 / elem_bits as i64, 16)
}

/// `makeTile` (ops_interfaces.cpp:222-232): a FULL tile returns the
/// original value; a partial tile is a VPU.Slice with the tile's
/// static offsets/sizes. The const half of VPU::SliceOp::fold
/// (slice.cpp:153-158, the `#const.SubView` transform) lands at the
/// next canonicalizer — the tiling itself creates plain Slices.
pub(crate) fn make_tile(
    ctx: &mut IrContext,
    op: OpId,
    orig: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> Result<ValueId, PassError> {
    let orig_ty = ctx.value_type(orig).clone();
    if orig_ty.shape.raw() == sizes {
        return Ok(orig);
    }
    let mut tile_shape = orig_ty.shape.raw().to_vec();
    if tile_shape.len() != sizes.len() {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "a {}-D operand under a {}-D tile — no reference form \
                 (makeTile requires matching ranks)",
                tile_shape.len(),
                sizes.len()
            ),
        });
    }
    for (d, &s) in sizes.iter().enumerate() {
        tile_shape[d] = s;
    }
    let tile_ty = crate::vpux::ir::types::NdType {
        bounds: None,
        order_explicit: false,
        shape: crate::vpux::ir::types::Shape(tile_shape),
        strides: None,
        // SliceOp::inferReturnTypes (slice.cpp:61-88) — the tile type
        // is the INPUT type changeShape'd: order/mem/elem — incl. the
        // quant decoration — VERBATIM (the (j.50) gate_up pallet loss:
        // the K-split weight tiles dropped !quant.quantile here)
        ..orig_ty.clone()
    };
    let loc = ctx.op(op).loc.clone().unwrap_or_default();
    let slice = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPU", "Slice"),
        vec![orig],
        vec![tile_ty],
        Some(loc),
        crate::vpux::ir::InsertPos::Before(op),
    );
    ctx.set_attr(
        slice,
        "static_offsets",
        crate::vpux::ir::Attribute::IntArray(offsets.to_vec()),
    );
    ctx.set_attr(
        slice,
        "static_sizes",
        crate::vpux::ir::Attribute::IntArray(sizes.to_vec()),
    );
    Ok(ctx.op(slice).results[0])
}

/// The tile search (EnsureNCEOpSizeRequirements::matchAndRewrite
/// :277-295): per dim in tileDimOrder, increment `nTilesOnDim[dim]`
/// until every tile's dim is within its threshold. On the golden
/// config `dimThresholds` is VPU_DIMENSION_LIMIT everywhere
/// (numClusters = 1 kills the SOK C-extension :280-282) and
/// getTileDimOrder puts C first for both firing classes
/// (NCEConvolution: isNCEWithInt4Weights && !isNCEWithInt4Weights
/// Supported (false on NPU40XX — arch37xx's interface is reused,
/// NPU40XX/interfaces_registry.cpp:61-62) -> getTileDimOrderByShape(
/// Filter::OC, Act::H), the FFN filter OC 17920 > act H 1 -> {C,H,W};
/// NCEEltwise: outputShape[C]/16 < outputShape[H] ? {H,C,W} :
/// {C,H,W} — the lm_head's 151936/16 >> 1 -> {C,H,W}).
fn tile_counts_for_over_limit_c(out_shape: &[i64], out_c: usize) -> Result<Vec<i64>, PassError> {
    let oc = out_shape[out_c];
    let elem_bits = 16; // the f16 activations (every firing form)
    let alignment = nce_alignment(elem_bits);
    let mut divisors = vec![1i64; out_shape.len()];
    let mut n = 1i64;
    loop {
        if n > oc {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "the tile search exhausted the C dim ({oc}) without a \
                     legal tile — no reference form"
                ),
            });
        }
        divisors[out_c] = n;
        let alignment_vec: Vec<i64> = (0..out_shape.len())
            .map(|d| if d == out_c { alignment } else { 1 })
            .collect();
        let tiles =
            fill_divided_tiles(&divisors, out_shape, &alignment_vec).ok_or_else(|| PassError {
                pass: PASS,
                message: "fillDividedTiles failed (remainder <= 0)".to_string(),
            })?;
        // isSupportedTileSize (:258-275): every tile's dimToTile within
        // the threshold (8192); the backInferred-input check only runs
        // for dimToTile != outChannelDim (:266-269) — C needs none
        if tiles.iter().all(|t| t.shape[out_c] <= VPU_DIMENSION_LIMIT) {
            return Ok(divisors);
        }
        n += 1;
    }
}

/// `applyTileStrategy` for a single-result NCE op (generate_tiling.cpp
/// :168-254, corpus-scoped to the C-out tiling of NCE.Convolution /
/// NCE.Eltwise): per tile, reifyTiles clones the op over tiled
/// operands (makeTile), then one ConcatOp reassembles the tile
/// results and replaces the original.
fn apply_c_tiling(
    ctx: &mut IrContext,
    op: OpId,
    out_c: usize,
    operand_tiles: &dyn Fn(&mut IrContext, &TileInfo) -> Result<Vec<ValueId>, PassError>,
    patch_attrs: &dyn Fn(&mut IrContext, OpId, &TileInfo),
) -> Result<(), PassError> {
    let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();
    let out_shape = out_ty.shape.raw().to_vec();
    let divisors = tile_counts_for_over_limit_c(&out_shape, out_c)?;
    let alignment = nce_alignment(16);
    let alignment_vec: Vec<i64> = (0..out_shape.len())
        .map(|d| if d == out_c { alignment } else { 1 })
        .collect();
    apply_tiling(
        ctx,
        op,
        out_c,
        &divisors,
        &alignment_vec,
        operand_tiles,
        patch_attrs,
    )
}

/// The shared application (generate_tiling.cpp:106-254 — reifyTiles +
/// applyTileStrategy): the tile clones with the verbatim attr carry,
/// the per-tile operand reification (backInferTileInfo's class arm)
/// and the reassembly Concat. MILE-25: the tilingStrategy-carrying
/// form (VPU.ApplyTiling, tiling_general_algorithm.cpp:15-34 — the
/// attr is REMOVED from the original before the clones are built, so
/// no tile carries it and the pattern cannot re-fire).
fn apply_tiling(
    ctx: &mut IrContext,
    op: OpId,
    dim: usize,
    divisors: &[i64],
    alignment: &[i64],
    operand_tiles: &dyn Fn(&mut IrContext, &TileInfo) -> Result<Vec<ValueId>, PassError>,
    patch_attrs: &dyn Fn(&mut IrContext, OpId, &TileInfo),
) -> Result<(), PassError> {
    if divisors.iter().all(|&d| d <= 1) {
        // :297-301 — a single tile needs no tiling
        return Ok(());
    }
    let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();
    let out_shape = out_ty.shape.raw().to_vec();
    let tiles = fill_divided_tiles(divisors, &out_shape, alignment).ok_or_else(|| PassError {
        pass: PASS,
        message: "fillDividedTiles failed on the final pass".to_string(),
    })?;
    // reifyTiles (generate_tiling.cpp:106-152) + the Concat
    // (:249-253): ConcatOp::create(rewriter, loc, resultType,
    // tileValues, tileOffsets)
    let mut tile_results = Vec::new();
    let mut tile_offsets = Vec::new();
    for tile in &tiles {
        let operands = operand_tiles(ctx, tile)?;
        let mut tile_shape = out_shape.clone();
        tile_shape[dim] = tile.shape[dim];
        let tile_ty = crate::vpux::ir::types::NdType {
            bounds: None,
            order_explicit: false,
            shape: crate::vpux::ir::types::Shape(tile_shape),
            strides: None,
            // the tiled op clone keeps the output type's components
            // verbatim (the quant decoration included)
            ..out_ty.clone()
        };
        let loc = ctx.op(op).loc.clone().unwrap_or_default();
        let clone = crate::vpux::ir::create_op_at(
            ctx,
            ctx.op(op).name.clone(),
            operands,
            vec![tile_ty],
            Some(loc),
            crate::vpux::ir::InsertPos::Before(op),
        );
        ctx.op_mut(clone).attrs = ctx.op(op).attrs.clone();
        // the clones must NOT carry the strategy (the reference removes
        // it from the original before cloning — applyTileStrategy's
        // mapper copies the op AFTER the removeAttr)
        ctx.op_mut(clone).attrs.remove("tilingStrategy");
        patch_attrs(ctx, clone, tile);
        tile_results.push(ctx.op(clone).results[0]);
        tile_offsets.push(tile.offsets.clone());
    }
    let loc = ctx.op(op).loc.clone().unwrap_or_default();
    let concat = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPU", "Concat"),
        tile_results,
        vec![out_ty],
        Some(loc),
        crate::vpux::ir::InsertPos::Before(op),
    );
    let flat: Vec<i64> = tile_offsets.iter().flatten().copied().collect();
    ctx.set_attr(
        concat,
        "static_offsets",
        crate::vpux::ir::Attribute::IntArray(flat),
    );
    let concat_v = ctx.op(concat).results[0];
    let orig_v = ctx.op(op).results[0];
    ctx.replace_all_uses_with(orig_v, concat_v);
    ctx.erase_op(op);
    Ok(())
}

/// The NCE.Convolution arm: backInferTileInfo
/// (nce_convolution.cpp:324-387) — the activation input tile is FULL
/// for a C-out tiling (the 1x1/stride-1/no-pad corpus form; a strided
/// or padded conv has no corpus firing form and errors loudly), the
/// filter tile is the filter shape with OC := tile C (:379-381), and
/// every trailing weights-table operand (weightsTable / scaleTable /
/// biasTable / zeroPoints) is OC-indexed on dim 0
/// (getWeightsTableTile et al., tile_utils.cpp).
fn tile_nce_convolution(ctx: &mut IrContext, op: OpId) -> Result<(), PassError> {
    let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();
    let divisors = tile_counts_for_over_limit_c(
        out_ty.shape.raw(),
        act_channel_dim(out_ty.shape.raw().len())?,
    )?;
    conv_c_tiling_with(ctx, op, divisors)
}

/// The conv C-tiling over explicit divisors (the band's
/// tile_counts_for_over_limit_c search OR ApplyTiling's
/// tilingStrategy attr — the same reifyTiles/applyTileStrategy body).
fn conv_c_tiling_with(ctx: &mut IrContext, op: OpId, divisors: Vec<i64>) -> Result<(), PassError> {
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array().map(|a| a.to_vec()))
        .unwrap_or_else(|| vec![1, 1]);
    let pad = ctx
        .get_attr(op, "pad")
        .and_then(|a| a.as_int_array().map(|a| a.to_vec()))
        .unwrap_or_else(|| vec![0, 0, 0, 0]);
    if strides.iter().any(|&s| s != 1) || pad.iter().any(|&p| p != 0) {
        return Err(PassError {
            pass: PASS,
            message: "a strided/padded NCE.Convolution needs tiling — \
                 backInferConvTile's window arithmetic (a corpus firing \
                 form does not exist; the LLM FFN/lm_head convs are \
                 1x1/stride-1/unpadded)"
                .to_string(),
        });
    }
    let out_c = act_channel_dim(ctx.value_type(ctx.op(op).results[0]).shape.raw().len())?;
    let input = ctx.op(op).operands[0];
    let filter = ctx.op(op).operands[1];
    let filter_ty = ctx.value_type(filter).clone();
    if filter_ty.shape.raw().len() != 4 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "a {}-D filter under the conv tiling — no reference form",
                filter_ty.shape.raw().len()
            ),
        });
    }
    let input_sizes = ctx.value_type(input).shape.raw().to_vec();
    let tables: Vec<ValueId> = ctx.op(op).operands[2..].to_vec();
    let table_tys: Vec<crate::vpux::ir::types::NdType> =
        tables.iter().map(|&v| ctx.value_type(v).clone()).collect();
    let alignment_vec: Vec<i64> = (0..divisors.len())
        .map(|d| if d == out_c { nce_alignment(16) } else { 1 })
        .collect();
    apply_tiling(
        ctx,
        op,
        out_c,
        &divisors,
        &alignment_vec,
        &|ctx, tile| {
            // operand 0: the full activation (makeTile passthrough —
            // the input tile is the whole input for a C-out tiling)
            let input_v = make_tile(ctx, op, input, &tile.offsets.clone(), &input_sizes)?;
            // operand 1: the filter, OC := tile C (:379-381)
            let mut f_sizes = filter_ty.shape.raw().to_vec();
            f_sizes[0] = tile.shape[out_c];
            let mut f_offsets = vec![0i64; f_sizes.len()];
            f_offsets[0] = tile.offsets[out_c];
            let filter_v = make_tile(ctx, op, filter, &f_offsets, &f_sizes)?;
            let mut operands = vec![input_v, filter_v];
            // the trailing OC-indexed tables (weightsTable / scale /
            // bias / zeroPoints — dim 0 is the OC index)
            for (i, ty) in table_tys.iter().enumerate() {
                let mut t_sizes = ty.shape.raw().to_vec();
                if t_sizes.is_empty() {
                    return Err(PassError {
                        pass: PASS,
                        message: "a scalar table operand under the conv \
                                  tiling — no reference form"
                            .to_string(),
                    });
                }
                t_sizes[0] = tile.shape[out_c];
                let mut t_offsets = vec![0i64; t_sizes.len()];
                t_offsets[0] = tile.offsets[out_c];
                operands.push(make_tile(ctx, op, tables[i], &t_offsets, &t_sizes)?);
            }
            Ok(operands)
        },
        &|ctx, clone, tile| {
            // adjustAttrs: the rawFilterShape's OC follows the tile
            let mut rfs = ctx
                .get_attr(clone, "static_raw_filter_shape")
                .and_then(|a| a.as_int_array().map(|a| a.to_vec()))
                .unwrap_or_else(|| filter_ty.shape.raw().to_vec());
            if !rfs.is_empty() {
                rfs[0] = tile.shape[out_c];
                ctx.set_attr(
                    clone,
                    "static_raw_filter_shape",
                    crate::vpux::ir::Attribute::IntArray(rfs),
                );
            }
        },
    )
}

/// The NCE.Eltwise arm: backInferTileInfo's default — every operand
/// takes the output tile's shape/offsets (the elementwise identity
/// mapping).
fn tile_nce_eltwise(ctx: &mut IrContext, op: OpId) -> Result<(), PassError> {
    let operands = ctx.op(op).operands.clone();
    let out_c = act_channel_dim(ctx.value_type(ctx.op(op).results[0]).shape.raw().len())?;
    apply_c_tiling(
        ctx,
        op,
        out_c,
        &|ctx, tile| {
            let mut ops = Vec::new();
            for &v in &operands {
                ops.push(make_tile(ctx, op, v, &tile.offsets, &tile.shape)?);
            }
            Ok(ops)
        },
        &|_ctx, _clone, _tile| {},
    )
}

/// MILE-25 — VPU.ApplyTiling's conv arm (tiling_general_algorithm
/// .cpp:15-34 → applyTileStrategy): apply an explicit tilingStrategy
/// ([1, n, 1, 1] — the C dim) to an NCE.Convolution. The operand
/// reification is the same backInferTileInfo conv arm the band uses
/// (the full activation input, the filter/weights-table operands
/// OC-sliced on dim 0, adjustAttrs' rawFilterShape patch).
pub fn apply_strategy_conv_c(ctx: &mut IrContext, op: OpId, n_tiles: i64) -> Result<(), PassError> {
    let rank = ctx.value_type(ctx.op(op).results[0]).shape.raw().len();
    let out_c = act_channel_dim(rank)?;
    let mut divisors = vec![1i64; rank];
    divisors[out_c] = n_tiles;
    conv_c_tiling_with(ctx, op, divisors)
}

/// MILE-25 — VPU.ApplyTiling's eltwise arm: apply an explicit
/// tilingStrategy to an eltwise-class op (VPU.Convert — every operand
/// takes the output tile, backInferEltwiseTile, core/tiling.cpp
/// :3492-3521; the H-dim alignment is 1 — the reference's own tiles
/// [1,2,576,128]+[1,2,575,128] on the 1151-deep KV converts are
/// UNALIGNED remainders, apply-tiling's own trace).
pub fn apply_strategy_eltwise(
    ctx: &mut IrContext,
    op: OpId,
    dim: usize,
    n_tiles: i64,
) -> Result<(), PassError> {
    let operands = ctx.op(op).operands.clone();
    let mut divisors = vec![1i64; ctx.value_type(ctx.op(op).results[0]).shape.raw().len()];
    divisors[dim] = n_tiles;
    let alignment = vec![1i64; divisors.len()];
    apply_tiling(
        ctx,
        op,
        dim,
        &divisors,
        &alignment,
        &|ctx, tile| {
            let mut ops = Vec::new();
            for &v in &operands {
                ops.push(make_tile(ctx, op, v, &tile.offsets, &tile.shape)?);
            }
            Ok(ops)
        },
        &|_ctx, _clone, _tile| {},
    )
}

/// LFM r13 — VPU.ApplyTiling's DEPTHWISE C-arm: the DW conv's OC tile
/// slices the input's C as well (the depthwise binding in.C == out.C —
/// backInferConvTile's per-group form; the FFN-gating [8192,16,1,1]
/// weights class). The filter takes the OC-slice on dim 0 and the
/// trailing OC-indexed tables their dim-0 slices — the conv C-arm's
/// own operands, with the input C-SLICED instead of shared.
pub fn apply_strategy_dw_conv_c(
    ctx: &mut IrContext,
    op: OpId,
    n_tiles: i64,
) -> Result<(), PassError> {
    let input = ctx.op(op).operands[0];
    let filter = ctx.op(op).operands[1];
    let input_sizes = ctx.value_type(input).shape.raw().to_vec();
    let filter_ty = ctx.value_type(filter).clone();
    let tables: Vec<ValueId> = ctx.op(op).operands[2..].to_vec();
    let table_tys: Vec<crate::vpux::ir::types::NdType> =
        tables.iter().map(|&v| ctx.value_type(v).clone()).collect();
    let mut divisors = vec![1i64; input_sizes.len()];
    divisors[1] = n_tiles;
    let alignment = vec![1i64; divisors.len()];
    apply_tiling(
        ctx,
        op,
        1,
        &divisors,
        &alignment,
        &|ctx, tile| {
            // operand 0: the input C-slice (offsets/shape mirror the
            // output tile's C — the depthwise binding)
            let mut in_sizes = input_sizes.clone();
            in_sizes[1] = tile.shape[1];
            let mut in_offsets = vec![0i64; in_sizes.len()];
            in_offsets[1] = tile.offsets[1];
            let input_v = make_tile(ctx, op, input, &in_offsets, &in_sizes)?;
            // operand 1: the filter, OC := tile C
            let mut f_sizes = filter_ty.shape.raw().to_vec();
            f_sizes[0] = tile.shape[1];
            let mut f_offsets = vec![0i64; f_sizes.len()];
            f_offsets[0] = tile.offsets[1];
            let filter_v = make_tile(ctx, op, filter, &f_offsets, &f_sizes)?;
            let mut operands = vec![input_v, filter_v];
            // the trailing OC-indexed tables (dim 0 is the OC index —
            // the conv C-arm's own form: the tile's OC count)
            for (i, ty) in table_tys.iter().enumerate() {
                let mut t_sizes = ty.shape.raw().to_vec();
                if t_sizes.is_empty() {
                    return Err(PassError {
                        pass: PASS,
                        message: "a scalar table operand under the DW conv \
                                  tiling — no reference form"
                            .to_string(),
                    });
                }
                t_sizes[0] = tile.shape[1];
                let mut t_offsets = vec![0i64; t_sizes.len()];
                t_offsets[0] = tile.offsets[1];
                operands.push(make_tile(ctx, op, tables[i], &t_offsets, &t_sizes)?);
            }
            Ok(operands)
        },
        &|ctx, clone, tile| {
            // adjustAttrs: the rawFilterShape's OC follows the tile
            let mut rfs = ctx
                .get_attr(clone, "static_raw_filter_shape")
                .and_then(|a| a.as_int_array().map(|a| a.to_vec()))
                .unwrap_or_else(|| filter_ty.shape.raw().to_vec());
            if !rfs.is_empty() {
                rfs[0] = tile.shape[1];
                ctx.set_attr(
                    clone,
                    "static_raw_filter_shape",
                    crate::vpux::ir::Attribute::IntArray(rfs),
                );
            }
        },
    )
}

/// LFM r13 — VPU.ApplyTiling's POOL W-arm: the 1x1/stride-1/unpadded
/// NCE.MaxPool (the SDPA mask pool) — every operand takes the output
/// tile verbatim (backInferPoolTile with kernel 1: the input tile IS
/// the output tile).
pub fn apply_strategy_pool_w(
    ctx: &mut IrContext,
    op: OpId,
    dim: usize,
    n_tiles: i64,
) -> Result<(), PassError> {
    apply_strategy_eltwise(ctx, op, dim, n_tiles)
}

/// LFM r13 — VPU.ApplyTiling's NCE.MatMul G-arm: the grouped 5-D form
/// ([G,H,N,W,C]) tiled over the G dim — the input and the weights take
/// the G-slice (backInferMatMulTile's per-group form: input
/// [G,...]→[g,...], weights [G,M,K,1,1]→[g,M,K,1,1]) and the trailing
/// G-indexed weights table its dim-0 slice.
pub fn apply_strategy_matmul_g(
    ctx: &mut IrContext,
    op: OpId,
    n_tiles: i64,
) -> Result<(), PassError> {
    let input = ctx.op(op).operands[0];
    let weights = ctx.op(op).operands[1];
    let input_sizes = ctx.value_type(input).shape.raw().to_vec();
    let weights_ty = ctx.value_type(weights).clone();
    let tables: Vec<ValueId> = ctx.op(op).operands[2..].to_vec();
    let table_tys: Vec<crate::vpux::ir::types::NdType> =
        tables.iter().map(|&v| ctx.value_type(v).clone()).collect();
    let mut divisors = vec![1i64; ctx.value_type(ctx.op(op).results[0]).shape.raw().len()];
    divisors[0] = n_tiles;
    let alignment = vec![1i64; divisors.len()];
    apply_tiling(
        ctx,
        op,
        0,
        &divisors,
        &alignment,
        &|ctx, tile| {
            // operand 0: the input G-slice
            let mut in_sizes = input_sizes.clone();
            in_sizes[0] = tile.shape[0];
            let mut in_offsets = vec![0i64; in_sizes.len()];
            in_offsets[0] = tile.offsets[0];
            let input_v = make_tile(ctx, op, input, &in_offsets, &in_sizes)?;
            // operand 1: the weights G-slice (dim 0 IS the G index)
            let mut w_sizes = weights_ty.shape.raw().to_vec();
            w_sizes[0] /= n_tiles;
            let mut w_offsets = vec![0i64; w_sizes.len()];
            w_offsets[0] = tile.offsets[0];
            let weights_v = make_tile(ctx, op, weights, &w_offsets, &w_sizes)?;
            let mut operands = vec![input_v, weights_v];
            // the trailing table ([G,M,1,1,4] — dim 0 IS the G index):
            // the G-slice mirrors the output tile's G offset directly
            for (i, ty) in table_tys.iter().enumerate() {
                let mut t_sizes = ty.shape.raw().to_vec();
                if t_sizes.is_empty() {
                    return Err(PassError {
                        pass: PASS,
                        message: "a scalar table operand under the MatMul \
                                  G tiling — no reference form"
                            .to_string(),
                    });
                }
                t_sizes[0] /= n_tiles;
                let mut t_offsets = vec![0i64; t_sizes.len()];
                t_offsets[0] = tile.offsets[0];
                operands.push(make_tile(ctx, op, tables[i], &t_offsets, &t_sizes)?);
            }
            Ok(operands)
        },
        &|ctx, clone, tile| {
            // adjustAttrs: the rawFilterShape's G follows the tile
            let mut rfs = ctx
                .get_attr(clone, "static_raw_filter_shape")
                .and_then(|a| a.as_int_array().map(|a| a.to_vec()))
                .unwrap_or_else(|| weights_ty.shape.raw().to_vec());
            if !rfs.is_empty() {
                rfs[0] = tile.shape[0];
                ctx.set_attr(
                    clone,
                    "static_raw_filter_shape",
                    crate::vpux::ir::Attribute::IntArray(rfs),
                );
            }
        },
    )
}

/// LFM r16-pf — VPU.ApplyTiling's broadcast-eltwise arm: the
/// lm_head multiply_scales VPU.Multiply ([1,1,4,4] x [1,65536,1,1] ->
/// [1,65536,4,4], auto_broadcast NUMPY).
/// backInferEltwiseTile's "Handle broadcasted inputs" clamp
/// (core/tiling.cpp:3504-3510): a broadcast dim (operand shape 1)
/// takes tile shape 1 / offset 0 — makeTile's full-tile passthrough
/// then feeds the operand WHOLE to every tile (the reference's own
/// product: the [1,1,4,4] buffer is the same SSA in all five
/// SW.Kernel tiles, r16-pf-bufferize.ir:82910-82962). The C
/// alignment is getSWEltwiseAlignment's NPU40XX innermost rule
/// (sw_utils.cpp:2026-2060: opsNeedInnermostDimAlignment's
/// Multiply/Divide/Subtract/Add class with differing innermost
/// operand dims; 64 B / 2 B = 32 f16 elements) — the reference's own
/// tiles [13120 x 4, 13056].
pub fn apply_strategy_eltwise_broadcast(
    ctx: &mut IrContext,
    op: OpId,
    dim: usize,
    n_tiles: i64,
) -> Result<(), PassError> {
    let operands = ctx.op(op).operands.clone();
    let mut divisors = vec![1i64; ctx.value_type(ctx.op(op).results[0]).shape.raw().len()];
    divisors[dim] = n_tiles;
    let mut alignment = vec![1i64; divisors.len()];
    alignment[dim] = 32;
    let operand_shapes: Vec<Vec<i64>> = operands
        .iter()
        .map(|&v| ctx.value_type(v).shape.raw().to_vec())
        .collect();
    apply_tiling(
        ctx,
        op,
        dim,
        &divisors,
        &alignment,
        &|ctx, tile| {
            let mut ops = Vec::new();
            for (i, &v) in operands.iter().enumerate() {
                // the broadcast clamp: an operand's 1-dims keep tile
                // shape 1 / offset 0 (core/tiling.cpp:3506-3510)
                let mut t_shape = tile.shape.clone();
                let mut t_offsets = tile.offsets.clone();
                for (d, &s) in operand_shapes[i].iter().enumerate() {
                    if s == 1 {
                        t_shape[d] = 1;
                        t_offsets[d] = 0;
                    }
                }
                ops.push(make_tile(ctx, op, v, &t_offsets, &t_shape)?);
            }
            Ok(ops)
        },
        &|_ctx, _clone, _tile| {},
    )
}

/// LFM r16-pf — VPU.ApplyTiling's pool W-arm for the STRIDED pool
/// (NCEAveragePoolOp::backInferTileInfo -> backInferPoolTile,
/// nce_average_pool.cpp:231-236 / core/tiling.cpp:1574-1615): the
/// input tile covering an output tile [o_lo, o_hi) spans
/// [o_lo*stride, (o_hi-1)*stride + kernel) per spatial dim
/// (solutionForOutputTile's window arithmetic; pad 0 on the pinned
/// forms). The pinned class carries kernel [8,1] / strides [8,1] — a
/// W-split's input tile is [1,C,out_H*8,out_W] (the reference's own
/// tiles: input [1,16,16,1024] under the output [1,16,2,1024],
/// r16-pf-bufferize.ir:14768+).
pub fn apply_strategy_pool_w_windowed(
    ctx: &mut IrContext,
    op: OpId,
    dim: usize,
    n_tiles: i64,
) -> Result<(), PassError> {
    let kernel = ctx
        .get_attr(op, "kernel_size")
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .unwrap_or_default();
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .unwrap_or_default();
    let pad = ctx
        .get_attr(op, "pad")
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .unwrap_or_default();
    if kernel.len() != 2 || strides.len() != 2 {
        return Err(PassError {
            pass: PASS,
            message: "a pool tiling without the 2-element kernel_size/strides \
                      attrs — no reference form"
                .to_string(),
        });
    }
    if pad.iter().any(|&p| p != 0) {
        return Err(PassError {
            pass: PASS,
            message: "a padded pool under the tiling — backInferPoolTile's \
                      inputForOutputDim pad arithmetic (a firing form does \
                      not exist; the pinned pools are pad-0)"
                .to_string(),
        });
    }
    if ctx.op(op).operands.len() != 1 {
        return Err(PassError {
            pass: PASS,
            message: "a scale/bias-table-carrying pool under the tiling — \
                      getScaleTableTile/getBiasTableTile (a firing form does \
                      not exist; the pinned pools carry no tables)"
                .to_string(),
        });
    }
    let input = ctx.op(op).operands[0];
    let input_sizes = ctx.value_type(input).shape.raw().to_vec();
    let mut divisors = vec![1i64; ctx.value_type(ctx.op(op).results[0]).shape.raw().len()];
    divisors[dim] = n_tiles;
    let alignment = vec![1i64; divisors.len()];
    let (ky, kx) = (kernel[0], kernel[1]);
    let (sy, sx) = (strides[0], strides[1]);
    apply_tiling(
        ctx,
        op,
        dim,
        &divisors,
        &alignment,
        &|ctx, tile| {
            // N/C pass through; H/W take the window arithmetic
            let mut in_sizes = input_sizes.clone();
            let mut in_offsets = vec![0i64; in_sizes.len()];
            in_sizes[2] = (tile.shape[2] - 1) * sy + ky;
            in_offsets[2] = tile.offsets[2] * sy;
            in_sizes[3] = (tile.shape[3] - 1) * sx + kx;
            in_offsets[3] = tile.offsets[3] * sx;
            Ok(vec![make_tile(ctx, op, input, &in_offsets, &in_sizes)?])
        },
        &|_ctx, _clone, _tile| {},
    )
}

/// The second conversion's tiling (the EnsureNCEOpSizeRequirements
/// rewrite, :215-307): an over-limit NCE op is tiled over the C dim.
/// Only the two LLM firing classes are translated (NCE.Convolution /
/// NCE.Eltwise); any other over-limit form errors loudly.
fn tile_illegal_nce_op(ctx: &mut IrContext, op: OpId) -> Result<(), PassError> {
    // the multi-result fused-reduce skip (:224-228)
    if ctx.op(op).results.len() > 1 {
        return Ok(());
    }
    let name = ctx.op(op).name.op.as_str();
    let in_ty = ctx.value_type(ctx.op(op).operands[0]);
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    let in_shape = in_ty.shape.raw().to_vec();
    let out_shape = out_ty.shape.raw().to_vec();
    let in_c = act_channel_dim(in_shape.len())?;
    let out_c = act_channel_dim(out_shape.len())?;
    let mut in_thresholds = vec![VPU_DIMENSION_LIMIT; in_shape.len()];
    let mut out_thresholds = vec![VPU_DIMENSION_LIMIT; out_shape.len()];
    if matches!(
        name,
        "NCE.DepthConvolution" | "NCE.MaxPool" | "NCE.AveragePool"
    ) {
        in_thresholds[in_c] = i64::MAX;
        out_thresholds[out_c] = i64::MAX;
    }
    let over_in = dims_over_limit(&in_shape, &in_thresholds);
    let over_out = dims_over_limit(&out_shape, &out_thresholds);
    if over_in.is_empty() && over_out.is_empty() {
        return Ok(());
    }
    // the corpus firing form: the output C dim over its threshold (the
    // input C may ride along — the Eltwise tiling slices it per tile,
    // the elementwise identity; a conv's input is never sliced on C,
    // so a conv with an over-limit input C stays loud)
    let input_c_ok =
        over_in.iter().all(|&d| d == in_c) && (name != "NCE.Convolution" || over_in.is_empty());
    if over_out.len() == 1 && over_out[0] == out_c && input_c_ok {
        return match name {
            "NCE.Convolution" => tile_nce_convolution(ctx, op),
            "NCE.Eltwise" => tile_nce_eltwise(ctx, op),
            _ => Err(PassError {
                pass: PASS,
                message: format!(
                    "VPU.{} at {:?} is over the output-size limit on C — \
                     the op class has no translated tiling arm (no corpus \
                     firing form; the LLM band fires only on NCE.Convolution \
                     and NCE.Eltwise)",
                    name,
                    ctx.op(op).loc
                ),
            }),
        };
    }
    Err(PassError {
        pass: PASS,
        message: format!(
            "VPU.{} at {:?} fails the output-size legality on a non-C dim \
             (or an input dim) — the spatial/input tiling arms of \
             EnsureNCEOpSizeRequirements (applyTileStrategy over H/W/N, \
             ensure_nce_ops_size_requirements.cpp:277-295) have no corpus \
             firing form; the LLM band tiles only over C",
            name,
            ctx.op(op).loc
        ),
    })
}

/// The first conversion's legality (safeRunOnFunc :807-831):
/// NCE.Convolution/NCE.MatMul ops are legal iff `inputShape[C] <=
/// maxTileIC` (or the concat-aligned skip — no corpus form, the
/// weights-Slice chain).
fn conv_ic_is_legal(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    let name = ctx.op(op).name.op.as_str();
    if name != "NCE.Convolution" && name != "NCE.MatMul" {
        return Ok(true);
    }
    let in_rank = ctx.value_type(ctx.op(op).operands[0]).shape.raw().len();
    let c = act_channel_dim(in_rank)?;
    let input_c = ctx.value_type(ctx.op(op).operands[0]).shape.raw()[c];
    Ok(input_c <= compute_max_pipelinable_ic())
}

/// The second conversion's legality (safeRunOnFunc :849-970):
/// NCEOpInterface ops are legal iff no input dim and no output dim is
/// over its threshold (VPU_DIMENSION_LIMIT everywhere under the
/// golden config: numClusters = 1 kills the SOK C-extension, and no op
/// carries a multiClusterStrategy attr), with the per-channel ops'
/// C-erase (:923-928) and SKIP_NONE OC enforcement.
fn output_ensurance_is_legal(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    if !is_nce_op(&ctx.op(op).name) {
        return Ok(true);
    }
    // multi-result NCE ops are always legal (the fused-reduce skip,
    // :855-859) — the substrate NCE ops are single-result
    let in_ty = ctx.value_type(ctx.op(op).operands[0]).clone();
    let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();
    let in_shape = in_ty.shape.raw().to_vec();
    let out_shape = out_ty.shape.raw().to_vec();
    let in_c = act_channel_dim(in_shape.len())?;
    let out_c = act_channel_dim(out_shape.len())?;
    let mut in_thresholds = vec![VPU_DIMENSION_LIMIT; in_shape.len()];
    let mut out_thresholds = vec![VPU_DIMENSION_LIMIT; out_shape.len()];
    // :923-928 — per-channel based NCE ops skip the C check (handled
    // later in the tiling pass)
    if matches!(
        ctx.op(op).name.op.as_str(),
        "NCE.DepthConvolution" | "NCE.MaxPool" | "NCE.AveragePool"
    ) {
        in_thresholds[in_c] = i64::MAX;
        out_thresholds[out_c] = i64::MAX;
    }
    // skipConvOC = skipEltwiseOC = SKIP_NONE at both call sites — the
    // OC limit is always enforced
    Ok(dims_over_limit(&in_shape, &in_thresholds).is_empty()
        && dims_over_limit(&out_shape, &out_thresholds).is_empty())
}

/// `EnsureNCEOpsSizeRequirementsPass` — the two options that differ
/// between the pinned call sites
/// (`enableDequantWeightEnsuranceBeforeStrategy`: true at
/// dialect/VPU/transforms/pipelines.cpp:130-133, false at
/// NPU40XX/:36-40; irrelevant on the corpus — no VPU.Dequantize
/// producers).
pub struct EnsureNCEOpsSizeRequirementsPass {
    pub enable_dequant_weight_ensurance_before_strategy: bool,
}

impl EnsureNCEOpsSizeRequirementsPass {
    pub fn new(enable_dequant_weight_ensurance_before_strategy: bool) -> Self {
        Self {
            enable_dequant_weight_ensurance_before_strategy,
        }
    }
}

impl Pass for EnsureNCEOpsSizeRequirementsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/ensure_nce_ops_size_requirements.cpp:802-1069"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            // conversion 1 (:807-841): the IC legality — an illegal
            // conv would be split by splitNCEConvolutionOverIC over IC
            // (the tiling machinery)
            for op in ctx.walk_block(body) {
                if !conv_ic_is_legal(ctx, op)? {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "VPU.{} at {:?} fails the IC legality (input C > \
                             maxTileIC = {}) — the IC split rewrite \
                             (splitNCEConvolutionOverIC, ensure_nce_ops_size_\
                             requirements.cpp:541-563) needs the tiling \
                             machinery that is not translated (the \
                             VPU.TilingStrategyAssignment gap owner); no \
                             corpus conv reaches here (the corpus ICs are \
                             16/128/256 against the 8192 limit)",
                            ctx.op(op).name.op,
                            ctx.op(op).loc,
                            compute_max_pipelinable_ic()
                        ),
                    });
                }
            }
            // conversion 2 (:849-977): the output ensurance — an
            // illegal NCE op would be tiled by EnsureNCEOpSizeRequirements
            // (applyTileStrategy). The dequant-weight skip arm
            // (:889-899): a conv whose filter is produced by
            // VPU.Dequantize stays legal before strategy assignment —
            // no corpus producer exists, the arm is translated for the
            // flag's own shape.
            let dequant_skip = |ctx: &IrContext, op: OpId| -> bool {
                if !self.enable_dequant_weight_ensurance_before_strategy {
                    return false;
                }
                if ctx.op(op).name.op != "NCE.Convolution" {
                    return false;
                }
                let filter = ctx.op(op).operands[1];
                ctx.defining_op(filter)
                    .map(|d| ctx.op(d).name == OpName::new("VPU", "Dequantize"))
                    .unwrap_or(false)
            };
            for op in ctx.walk_block(body) {
                if dequant_skip(ctx, op) {
                    continue;
                }
                if !output_ensurance_is_legal(ctx, op)? {
                    // MILE-24 — the tiling band: the over-limit op is
                    // tiled by applyTileStrategy (the two LLM firing
                    // classes translated; anything else errors loudly
                    // inside)
                    tile_illegal_nce_op(ctx, op)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{InsertPos, OpBuilder};

    fn ty(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// one func with a single VPU.NCE.Convolution (input, filter,
    /// weights-table operands; the mnist conv1 shapes by default)
    fn conv_module(input: Vec<i64>, filter: Vec<i64>, out: Vec<i64>) -> IrContext {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let in_val = ctx.add_block_arg(body, ty(input));
        let f_val = ctx.add_block_arg(body, ty(filter));
        let w_val = ctx.add_block_arg(body, ty(vec![out[1], 1, 1, 4]));
        let conv = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCE.Convolution"),
            vec![in_val, f_val, w_val],
            vec![ty(out)],
            Some("Conv_test".to_string()),
            InsertPos::Before(ret),
        );
        let out_val = ctx.op(conv).results[0];
        ctx.op_mut(ret).operands = vec![out_val];
        ctx.values[out_val.0 as usize]
            .uses
            .push(crate::vpux::ir::Use {
                op: ret,
                operand: 0,
            });
        ctx
    }

    /// THE MNIST FORM (the live dump's conv1): input [1,16,28,28],
    /// filter [16,16,5,5] — the pass is a NO-OP (both dump-proven
    /// occurrences).
    #[test]
    fn mnist_conv_passes_the_legality() {
        let mut ctx = conv_module(vec![1, 16, 28, 28], vec![16, 16, 5, 5], vec![1, 16, 28, 28]);
        EnsureNCEOpsSizeRequirementsPass::new(true)
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let convs = ctx
            .walk_block(ctx.module_block())
            .iter()
            .filter(|&&o| ctx.op(o).name == OpName::new("VPU", "NCE.Convolution"))
            .count();
        assert_eq!(convs, 1, "the conv is untouched");
    }

    /// the FC conv (IC 256, the dump's [1,256,1,1] input) — legal.
    #[test]
    fn fc_conv_ic_256_is_legal() {
        let mut ctx = conv_module(vec![1, 256, 1, 1], vec![16, 256, 1, 1], vec![1, 16, 1, 1]);
        EnsureNCEOpsSizeRequirementsPass::new(false)
            .run(&mut ctx, &PassContext::default())
            .unwrap();
    }

    /// an over-limit IC (the zdec2-scale shapes scaled past the 8192
    /// limit) — the loud IC-split gap error.
    #[test]
    fn over_limit_ic_errors_loudly() {
        let mut ctx = conv_module(vec![1, 9000, 4, 4], vec![16, 9000, 1, 1], vec![1, 16, 4, 4]);
        let err = EnsureNCEOpsSizeRequirementsPass::new(true)
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert_eq!(err.pass, PASS);
        assert!(
            err.message.contains("IC legality") && err.message.contains("TilingStrategyAssignment"),
            "the loud form: {}",
            err.message
        );
    }

    /// an over-limit spatial dim — the loud output-ensurance gap
    /// error (the wave-7 flip mechanism now landing on the translated
    /// member's own legality).
    #[test]
    fn over_limit_spatial_dim_errors_loudly() {
        let mut ctx = conv_module(
            vec![1, 16, 9000, 8],
            vec![16, 16, 1, 1],
            vec![1, 16, 9000, 8],
        );
        let err = EnsureNCEOpsSizeRequirementsPass::new(true)
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert_eq!(err.pass, PASS);
        assert!(
            err.message.contains("output-size legality"),
            "the loud form: {}",
            err.message
        );
    }

    /// NCE.MaxPool erases the C dim from the check (the per-channel
    /// skip, :923-928) — a C-over-limit pool with legal spatial dims
    /// passes.
    #[test]
    fn per_channel_pool_skips_the_c_check() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let in_val = ctx.add_block_arg(body, ty(vec![1, 9000, 4, 4]));
        let pool = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCE.MaxPool"),
            vec![in_val],
            vec![ty(vec![1, 9000, 4, 4])],
            Some("Pool_test".to_string()),
            InsertPos::Before(ret),
        );
        let out_val = ctx.op(pool).results[0];
        ctx.op_mut(ret).operands = vec![out_val];
        ctx.values[out_val.0 as usize]
            .uses
            .push(crate::vpux::ir::Use {
                op: ret,
                operand: 0,
            });
        EnsureNCEOpsSizeRequirementsPass::new(true)
            .run(&mut ctx, &PassContext::default())
            .unwrap();
    }

    /// non-NCE ops are always legal (the markUnknownOpDynamicallyLegal
    /// default).
    #[test]
    fn non_nce_ops_are_untouched() {
        let mut ctx = conv_module(vec![1, 16, 28, 28], vec![16, 16, 5, 5], vec![1, 16, 28, 28]);
        let conv = ctx
            .walk_block(ctx.module_block())
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("VPU", "NCE.Convolution"))
            .copied()
            .unwrap();
        ctx.op_mut(conv).name = OpName::new("VPU", "MatMul");
        EnsureNCEOpsSizeRequirementsPass::new(true)
            .run(&mut ctx, &PassContext::default())
            .unwrap();
    }
}
