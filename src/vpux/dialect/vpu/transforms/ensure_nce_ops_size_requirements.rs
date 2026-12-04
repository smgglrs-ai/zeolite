//! VPU.EnsureNCEOpsSizeRequirements — dialect/VPU/transforms/passes/
//! ensure_nce_ops_size_requirements.cpp (1083 l), 1:1 (corpus-scoped
//! where marked).
//!
//! The NCE size-alignment enforcement: two `applyPartialConversion`
//! rounds — the IC legality (EnsureConvICRequirements:
//! `inputShape[C] <= computeMaxPipelinableIC`) and the output
//! ensurance (EnsureNCEOpSizeRequirements: every input/output dim
//! within the per-dim thresholds, `VPU_DIMENSION_LIMIT` by default).
//! Illegal ops would be re-derived by the tiling rewrite
//! (splitNCEConvolutionOverIC / applyTileStrategy) — the same
//! machinery `VPU.TilingStrategyAssignment` needs; a corpus op that
//! FAILS a legality check errors loudly naming that machinery (no
//! corpus form — the live dumps prove it).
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
use crate::vpux::ir::{IrContext, OpId, OpName};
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
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "VPU.{} at {:?} fails the output-size legality \
                             (a dim over VPU_DIMENSION_LIMIT = {}) — the \
                             tiling rewrite (EnsureNCEOpSizeRequirements -> \
                             applyTileStrategy, ensure_nce_ops_size_\
                             requirements.cpp:215-307) is not translated \
                             (the VPU.TilingStrategyAssignment gap owner); \
                             no corpus NCE op reaches here (the corpus dims \
                             are <= 128)",
                            ctx.op(op).name.op,
                            ctx.op(op).loc,
                            VPU_DIMENSION_LIMIT
                        ),
                    });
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
