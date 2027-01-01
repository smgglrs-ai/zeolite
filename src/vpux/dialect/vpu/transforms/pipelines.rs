//! `VPU::arch40xx::buildDefaultHWPipeline` — the VPU-dialect DefaultHW
//! pipeline of NPU40XX, PINNED 1:1 in its flattened, option-resolved
//! form (NPU40XX/dialect/VPU/transforms/pipelines.cpp:100-186 @ 0ce4ad625,
//! flattened through `buildIncrementalPipeline` (:21-75),
//! `buildTilingPipeline` (dialect/VPU/transforms/pipelines.cpp:171-227),
//! `buildVFPipeline` (:292-320), `buildNCEWorkloadsPipeline`
//! (NPU40XX :80-93), `buildWeightsSparsityPipeline` (dialect :125-133)
//! and `buildActivationSparsityPipeline` (dialect :101-119)).
//!
//! # The golden-config option resolution (CORRECTED vs wave 6)
//!
//! The vcl harness compiles DefaultHW from the option DEFAULTS (the
//! empty COMPILATION_MODE_PARAMS parse) with the oracle device
//! descriptor (device_id 0x643E, **tile_count = 1** —
//! model_preprocessor.cpp:138-153 `getValidTileValue`: no user
//! MAX_TILES ⇒ the tile count IS the device descriptor's). The
//! dialect-pipeline options are `DefaultHWOptions40XX`
//! (NPU40XX/pipeline_options.hpp:22-31) — a multiple inheritance of the
//! IE/VPU/VPUIP arch40xx option sets over ONE virtually-shared
//! `mlir::detail::PassOptions` base (the fork's PassOptions.h:
//! `PassPipelineOptions<T> : public virtual detail::PassOptions`), so
//! every same-named option copies UNCONDITIONALLY by argument name
//! through the converting constructors
//! (`matchAndCopyOptionValuesFrom`, the fork's PassRegistry.cpp:280-291
//! — it copies `getValue()`, default values included). Resolved:
//!
//! | option | value | citation |
//! |---|---|---|
//! | enableSMPipeline | false | VPU DefaultHWOptionsDialectBase, dialect/VPU/transforms/passes.hpp:766-768 |
//! | enableConcatRepeatingBlockOutlining | **true** | core/pipelines_options.hpp:150-152 |
//! | enableSEPtrsOperations | **true** | PublicOptions(arch) ctor, core/public_options.hpp:69-71 + 173-177 (`arch >= NPU40XX`) |
//! | enableWeightsSparsity | **true** | core/public_options.hpp:66-67 (cl::init(true)) |
//! | enableActivationSparsity | **"auto" ⇒ ENABLED** | PublicOptions(arch) ctor (:58-66, :173-177) + sparsity_utils.cpp:50-55 (AUTO counts as enabled) |
//! | actSparsityProfile | "S0" | NPU40XX VU passes.hpp:36-38 (⇒ the S1-only FuseSparsityOps(false) member is dropped) |
//! | enableShaveCodeGen | false | core/pipelines_options.hpp:296-298 |
//! | enableScfComputeOpsOutlining | false | core:215-217 |
//! | enableBoundedTensorsToDynamicDimsMask | **true** | core:217-219 |
//! | enableEntireMainContentOutlining | **true** | core:229-232 |
//! | enableVerticalFusion | **true** | VPU DefaultHWOptionsDialectBase passes.hpp:788-790 — copied BY NAME into MCAndTilingOptionsBase/TilingOptions (their own init is false) |
//! | enableVerticalFusionPipelining ("pipelining") | **true** | core:152-155 (DefaultHWOptionsBase) → TilingOptions by name |
//! | enableOutputPipelining | **true** | public_options.hpp:87-89 → TilingOptions by name |
//! | enablePrefetchTiling ("prefetching") | true | core:148-150 |
//! | enableVPUNNCostForTiling | true | NPU40XX VU passes.hpp:41-44 |
//! | enableTilingFullSearchSpace | false | NPU40XX VU passes.hpp:39-41 |
//! | enableLegacyConvSplitOverIC | true | TilingOptions' own init (dialect passes.hpp:144-147; no same-named source) |
//! | enableReorderConcatBranches | true | DefaultHWOptionsDeviceBase, NPU40XX/core/pipelines_options.hpp:32-35 |
//! | enableExplicitDistributionInfoAttr | true | NPU40XX/core/pipelines_options.hpp:25-28 |
//! | workloadManagementMode | PWLM_V0_1_PAGES | PublicOptions ctor skips 40XX (:178-180) + MCAndTilingOptionsBase init |
//! | enableWeightsSwizzling | true | NPU40XX/core/pipelines_options.hpp:41-44 |
//! | tile executor count | **1** | the oracle device descriptor (see above) |
//!
//! The wave-6 module doc recorded "sparsity OFF" for the DefaultHW
//! option set — that is CORRECTED here: weights sparsity, activation
//! sparsity (AUTO) and SE-ptrs operations are all ON in the golden
//! config (they are opt-OUT options). The 40XX reference lit test
//! `default_hw_mode_40XX.mlir` confirms the members run (and
//! `#const.Sparsify<false>` + GroupSparseTensor appears on NCE weights).
//! The 1-tile oracle then kills the whole multi-cluster/distributed
//! machinery INSIDE those members (see the fire analysis).
//!
//! # The fire analysis discipline
//!
//! Every member is one of three kinds, and the kinds are LOAD-BEARING:
//! - [`VpuEntry::Pass`] — translated 1:1 (runs its real logic).
//! - [`VpuEntry::NoOp`] — a PROVEN no-op: the reference matcher/guard
//!   provably cannot fire on the IR the pipeline sees. The proof is
//!   SELF-CHECKING at run time (the absent trigger op must still be
//!   absent); the day a trigger appears — e.g. when stage 2
//!   (ConvertIEToVPUNCE) lands NCE ops — the proof FAILS LOUDLY and
//!   names the translation debt. A `ConfigGuard` proof is a guard that
//!   lives in the REFERENCE itself (e.g. `tileOp.getCount() < 2`).
//! - [`VpuEntry::Gap`] — untranslated and corpus-relevant (or not yet
//!   assessable); running it errors loudly.

use crate::vpux::dialect::vpu::transforms::adjust_memory_space::AdjustMemorySpacePass;
use crate::vpux::dialect::vpu::transforms::convert_op_to_dma_for_performant_execution::ConvertOpToDMAForPerformantExecutionPass;
use crate::vpux::dialect::vpu::transforms::ensure_nce_ops_size_requirements::EnsureNCEOpsSizeRequirementsPass;
use crate::vpux::ir::types::{DimsOrder, MemoryKind};
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::canonicalizer::CanonicalizerPass;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError, UntranslatedPass};

/// VPU ops implementing `VPU::NCEOpInterface` (the AdjustMemorySpace /
/// workloads-split trigger class) — tblgen/vpux/compiler/dialect/VPU/
/// ops/nce.td + the NCE ops declared under ops/{convolution,pooling,
/// reduce}.td with the interface. The registry-known corpus set.
pub const NCE_INTERFACE_OPS: &[&str] = &[
    "NCE.Convolution",
    "NCE.CompressConvolution",
    "NCE.DepthConvolution",
    "NCE.MatMul",
    "NCE.Eltwise",
    "NCE.Permute",
    "NCE.MaxPool",
    "NCE.AveragePool",
    "NCE.Interpolate",
    "NCE.Reduce",
    "NCEGroupConvolution",
];

/// VPU ops implementing `VPU::TilingBuilderOpInterface` that the corpus
/// can produce (the TilingStrategyAssignment / OutputPipelineTiling
/// trigger class) — per-op trait lists in tblgen .../VPU/ops/*.td:
/// MatMul (convolution.td:169-177), RoPE (specialized.td:643-651),
/// Gather (data_movement.td:375-383), Add (eltwise.td:14-23).
pub const TILING_BUILDER_CORPUS_OPS: &[&str] = &["MatMul", "RoPE", "Gather", "Add"];

/// VPU ops implementing `VPU::VerticalFusionOpInterface` among the
/// corpus ops (WrapVerticalFusionRegion's trigger class):
/// RoPE (specialized.td:647 — AND `isVFSupported()` defaults to TRUE,
/// ops_interfaces.td:683-690, RoPE does not override it) and
/// Add (eltwise.td:24). MatMul/Gather do NOT implement it.
pub const VF_INTERFACE_CORPUS_OPS: &[(&str, bool)] = &[("RoPE", true), ("Add", true)];

// ---------------------------------------------------------------------------
// The entry kinds
// ---------------------------------------------------------------------------

/// The condition under which a reference member provably cannot fire.
pub enum NoOpCondition {
    /// No op with this exact name exists anywhere in the module (the
    /// reference pattern's root op / the pass's walk target).
    AbsentOp(&'static str, &'static str),
    /// No op with any of these names exists (multi-pattern roots).
    AbsentOps(&'static [(&'static str, &'static str)]),
    /// No op whose name starts with this prefix exists (the
    /// `VPU.NCE*` interface class).
    AbsentOpPrefix(&'static str, &'static str),
    /// A run-time predicate over the module (the precise firing
    /// precondition, checked — not assumed).
    Predicate(&'static str, fn(&IrContext) -> bool),
    /// The guard lives in the REFERENCE itself (an early return under
    /// the golden config, or a type/op class this substrate cannot
    /// produce). Cited; cannot be re-checked at run time.
    ConfigGuard,
}

/// A member proven not to fire — with the self-checking proof.
pub struct ProvenNoOpPass {
    pub id: &'static str,
    pub citation: &'static str,
    pub condition: NoOpCondition,
}

fn op_exists(ctx: &IrContext, dialect: &str, name: &str) -> bool {
    ctx.walk_block(ctx.module_block())
        .into_iter()
        .any(|o| ctx.op(o).name == OpName::new(dialect, name))
}

fn op_prefix_exists(ctx: &IrContext, dialect: &str, prefix: &str) -> bool {
    ctx.walk_block(ctx.module_block())
        .into_iter()
        .any(|o| ctx.op(o).name.dialect == dialect && ctx.op(o).name.op.starts_with(prefix))
}

impl ProvenNoOpPass {
    /// The proof check — `Ok(())` when it holds, the loud translation
    /// debt when it does not.
    pub fn verify(&self, ctx: &IrContext) -> Result<(), PassError> {
        let broken = |detail: String| PassError {
            pass: self.id,
            message: format!(
                "no-op proof broken on this IR ({detail}) — the member FIRES here and is \
                 untranslated; reference: {}",
                self.citation
            ),
        };
        match &self.condition {
            NoOpCondition::AbsentOp(d, n) => {
                if op_exists(ctx, d, n) {
                    return Err(broken(format!("{d}.{n} is present")));
                }
            }
            NoOpCondition::AbsentOps(names) => {
                for (d, n) in *names {
                    if op_exists(ctx, d, n) {
                        return Err(broken(format!("{d}.{n} is present")));
                    }
                }
            }
            NoOpCondition::AbsentOpPrefix(d, p) => {
                if op_prefix_exists(ctx, d, p) {
                    return Err(broken(format!("a {d}.{p}* op is present")));
                }
            }
            NoOpCondition::Predicate(desc, f) => {
                if !f(ctx) {
                    return Err(broken(desc.to_string()));
                }
            }
            NoOpCondition::ConfigGuard => {}
        }
        Ok(())
    }
}

impl Pass for ProvenNoOpPass {
    fn name(&self) -> &'static str {
        self.id
    }
    fn reference(&self) -> &'static str {
        self.citation
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        self.verify(ctx)
    }
}

/// One VPU DefaultHW pipeline entry.
pub enum VpuEntry {
    Pass(Box<dyn Pass>),
    NoOp(ProvenNoOpPass),
    Gap(UntranslatedPass),
}

impl VpuEntry {
    pub fn name(&self) -> &'static str {
        match self {
            VpuEntry::Pass(p) => p.name(),
            VpuEntry::NoOp(n) => n.id,
            VpuEntry::Gap(g) => g.name(),
        }
    }

    /// Run one entry (the gap errors loudly, as everywhere).
    pub fn run(&mut self, ctx: &mut IrContext, pc: &PassContext) -> Result<(), PassError> {
        match self {
            VpuEntry::Pass(p) => p.run(ctx, pc),
            VpuEntry::NoOp(n) => n.run(ctx, pc),
            VpuEntry::Gap(g) => g.run(ctx, pc),
        }
    }
}

#[allow(dead_code)]
fn gap(id: &'static str, citation: &'static str) -> VpuEntry {
    VpuEntry::Gap(UntranslatedPass {
        id,
        citation,
        wave: 7,
    })
}

fn noop(id: &'static str, citation: &'static str, condition: NoOpCondition) -> VpuEntry {
    VpuEntry::NoOp(ProvenNoOpPass {
        id,
        citation,
        condition,
    })
}

fn canon() -> VpuEntry {
    VpuEntry::Pass(Box::new(VpuCanonicalizerSlot))
}

// ---------------------------------------------------------------------------
// The EnsureNCEOpsSizeRequirements call-site slots (the #1/#2 pinned
// positions keep their names; the two call sites differ only in
// enableDequantWeightEnsuranceBeforeStrategy)
// ---------------------------------------------------------------------------

/// dialect/VPU/transforms/pipelines.cpp:130-133 — (true, **true**,
/// SKIP_NONE, SKIP_NONE, false).
pub struct EnsureNCEOpsSizeRequirementsSlot1;

impl Pass for EnsureNCEOpsSizeRequirementsSlot1 {
    fn name(&self) -> &'static str {
        "VPU.EnsureNCEOpsSizeRequirements#1"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/pipelines.cpp:130-133 -> ensure_nce_ops_size_requirements.cpp:802-1069"
    }
    fn run(&mut self, ctx: &mut IrContext, pc: &PassContext) -> Result<(), PassError> {
        EnsureNCEOpsSizeRequirementsPass::new(true).run(ctx, pc)
    }
}

/// NPU40XX/dialect/VPU/transforms/pipelines.cpp:36-40 — (true,
/// **false**, SKIP_NONE, SKIP_NONE, false).
pub struct EnsureNCEOpsSizeRequirementsSlot2;

impl Pass for EnsureNCEOpsSizeRequirementsSlot2 {
    fn name(&self) -> &'static str {
        "VPU.EnsureNCEOpsSizeRequirements#2"
    }
    fn reference(&self) -> &'static str {
        "NPU40XX/dialect/VPU/transforms/pipelines.cpp:36-40 -> ensure_nce_ops_size_requirements.cpp:802-1069"
    }
    fn run(&mut self, ctx: &mut IrContext, pc: &PassContext) -> Result<(), PassError> {
        EnsureNCEOpsSizeRequirementsPass::new(false).run(ctx, pc)
    }
}

/// NPU40XX/dialect/VPU/transforms/pipelines.cpp:134-137 — OptimizeConcat#1
/// (optimizeOnlyOuterConcat=false), the first slot.
pub struct OptimizeConcatSlot1;

impl Pass for OptimizeConcatSlot1 {
    fn name(&self) -> &'static str {
        "VPU.OptimizeConcat#1"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/pipelines.cpp:134-137 -> optimize_concat.cpp:702-742"
    }
    fn run(&mut self, ctx: &mut IrContext, pc: &PassContext) -> Result<(), PassError> {
        crate::vpux::dialect::vpu::transforms::optimize_concat::OptimizeConcatPass.run(ctx, pc)
    }
}

/// NPU40XX/dialect/VPU/transforms/pipelines.cpp:41 — OptimizeConcat#2
/// (optimizeOnlyOuterConcat=false), the NPU40XX incremental slot.
pub struct OptimizeConcatSlot2;

impl Pass for OptimizeConcatSlot2 {
    fn name(&self) -> &'static str {
        "VPU.OptimizeConcat#2"
    }
    fn reference(&self) -> &'static str {
        "NPU40XX/dialect/VPU/transforms/pipelines.cpp:41 -> optimize_concat.cpp:702-742"
    }
    fn run(&mut self, ctx: &mut IrContext, pc: &PassContext) -> Result<(), PassError> {
        crate::vpux::dialect::vpu::transforms::optimize_concat::OptimizeConcatPass.run(ctx, pc)
    }
}

/// NPU40XX/dialect/VPU/transforms/pipelines.cpp:163 — OptimizeConcat#3
/// (optimizeOnlyOuterConcat=false), the nested tail slot.
pub struct OptimizeConcatSlot3;

impl Pass for OptimizeConcatSlot3 {
    fn name(&self) -> &'static str {
        "VPU.OptimizeConcat#3"
    }
    fn reference(&self) -> &'static str {
        "NPU40XX/dialect/VPU/transforms/pipelines.cpp:163 -> optimize_concat.cpp:702-742"
    }
    fn run(&mut self, ctx: &mut IrContext, pc: &PassContext) -> Result<(), PassError> {
        crate::vpux::dialect::vpu::transforms::optimize_concat::OptimizeConcatPass.run(ctx, pc)
    }
}

/// The `mlir::createCanonicalizerPass` slots of this pipeline run over
/// VPU-dialect IR. The substrate canonicalizer
/// ([`CanonicalizerPass`], wave 4) carries the IE fold hooks; the VPU
/// fold surface that could additionally fire is `VPU::AffineReshapeOp::
/// fold` (identity or const-input forms, IR/ops/affine_reshape.cpp:
/// 842-857) — the corpus ARs are neither, and this slot ASSERTS that
/// (a fold form appearing here is a loud divergence: the reference
/// would fold it, the substrate cannot yet).
pub struct VpuCanonicalizerSlot;

impl Pass for VpuCanonicalizerSlot {
    fn name(&self) -> &'static str {
        "mlir.canonicalizer"
    }
    fn reference(&self) -> &'static str {
        "the mlir canonicalizer slots of NPU40XX/dialect/VPU/transforms/pipelines.cpp (:112, :121, :164, :167, :173 + the sub-pipeline slots) over VPU IR"
    }
    fn run(&mut self, ctx: &mut IrContext, pc: &PassContext) -> Result<(), PassError> {
        CanonicalizerPass.run(ctx, pc)?;
        fold_vpu_affine_reshapes(ctx)?;
        if !no_foldable_vpu_form(ctx) {
            return Err(PassError {
                pass: "mlir.canonicalizer",
                message: "a VPU fold form is present (identity or const-fed \
                          VPU.AffineReshape — affine_reshape.cpp:842-857) that the \
                          substrate canonicalizer cannot fold"
                    .into(),
            });
        }
        Ok(())
    }
}

/// `VPU::AffineReshapeOp::fold` (VPU/IR/ops/affine_reshape.cpp:842-857)
/// — the identity arm, applied as the greedy driver applies every
/// `OpFoldResult` fold: replace all uses with the input, erase the op.
/// (The const-fed ContentAttr arm :849-853 has no corpus form — the
/// assert below keeps it loud if one ever appears.)
fn fold_vpu_affine_reshapes(ctx: &mut IrContext) -> Result<(), PassError> {
    use crate::vpux::ir::OpName;
    let candidates: Vec<crate::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name == OpName::new("VPU", "AffineReshape"))
        .collect();
    for op in candidates {
        let input = ctx.op(op).operands[0];
        let result = ctx.op(op).results[0];
        if ctx.value_type(input) == &ctx.value(result).ty {
            ctx.replace_all_uses_with(result, input);
            ctx.erase_op(op);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The corpus no-op predicates (each cites its reference precondition)
// ---------------------------------------------------------------------------

/// outline_entire_main_content.cpp:74-79 — the pass early-returns unless
/// main contains a MIX of func.call and non-call ops. The single-function
/// corpus has no calls at all.
fn main_has_no_call_noncall_mix(ctx: &IrContext) -> bool {
    for &f in &ctx.walk_block(ctx.module_block()) {
        if ctx.op(f).name != OpName::new("func", "func") {
            continue;
        }
        let body = ctx.exec_body_block(f);
        let mut has_call = false;
        let mut has_non_call = false;
        for &o in &ctx.block(body).ops {
            let n = &ctx.op(o).name;
            if n == &OpName::new("func", "return") {
                continue;
            }
            if n == &OpName::new("func", "call") {
                has_call = true;
            } else {
                has_non_call = true;
            }
        }
        if has_call && has_non_call {
            return false;
        }
    }
    true
}

/// efficient_ir_order.cpp:70-90 — the reorders act on NCE/SW-interface
/// compute-op sequences (multiple compute ops feeding common consumers)
/// and on Concat branches. With at most ONE compute op in a function and
/// no Concat, no rewrite can apply.
fn at_most_one_compute_op_and_no_concat(ctx: &IrContext) -> bool {
    // the corpus-relevant SW-interface ops (per-op trait lists in
    // tblgen .../VPU/ops/*.td): MatMul/RoPE/Gather/Add + the NCE class
    let mut compute: Vec<&str> = TILING_BUILDER_CORPUS_OPS.to_vec();
    compute.extend_from_slice(NCE_INTERFACE_OPS);
    for &f in &ctx.walk_block(ctx.module_block()) {
        if ctx.op(f).name != OpName::new("func", "func") {
            continue;
        }
        let body = ctx.exec_body_block(f);
        let n = ctx
            .block(body)
            .ops
            .iter()
            .filter(|&&o| {
                let od = ctx.op(o);
                (od.name.dialect == "VPU" && compute.contains(&od.name.op.as_str()))
                    || (od.name.dialect == "VPU" && od.name.op.starts_with("NCE"))
            })
            .count();
        if n > 1 {
            return false;
        }
        if op_prefix_exists_in(ctx, body, "VPU", "Concat") {
            return false;
        }
    }
    true
}

fn op_prefix_exists_in(
    ctx: &IrContext,
    block: crate::vpux::ir::BlockId,
    dialect: &str,
    prefix: &str,
) -> bool {
    ctx.walk_block(block)
        .into_iter()
        .any(|o| ctx.op(o).name.dialect == dialect && ctx.op(o).name.op.starts_with(prefix))
}

/// sparsify_weights.cpp:150-176 — every candidate must be a
/// `VPU::SparseOpInterface` op that `supportsSparseWeights` (which
/// requires `VPU::NCEOpInterface` with a weights-table operand and
/// ≥8-bit weights). No VPU.NCE* op ⇒ the walk finds nothing.
#[allow(dead_code)]
fn no_nce_op(ctx: &IrContext) -> bool {
    !op_prefix_exists(ctx, "VPU", "NCE")
}

/// wrap_vf_rewriter (v1):11-42 — `opNeedsTobeWrapped` requires the op to
/// implement `VPU::VerticalFusionOpInterface`; on the corpus only
/// RoPE/Add do (see VF_INTERFACE_CORPUS_OPS).
#[allow(dead_code)]
fn no_vf_interface_op(ctx: &IrContext) -> bool {
    !VF_INTERFACE_CORPUS_OPS
        .iter()
        .any(|(n, _)| op_exists(ctx, "VPU", n))
}

/// The VFPatternMatcher's three merge patterns root on Dequantize→Conv
/// chains and SDPA forms (vf_pattern_matcher.cpp:31-34,
/// patterns/dynamic_dequant_conv_vf_pattern.cpp,
/// patterns/sdpa_matmul_vf_pattern.cpp, patterns/sdpa_vf_pattern.cpp).
/// With no root, MergeVfSubgraphs merges nothing and
/// UnrollUnusedVerticalFusionRegion unwraps every wrapped region —
/// the wrap+merge+unroll family nets to identity (dump-proven on all
/// five corpus entries: the IR entering VfTiling is byte-identical to
/// the IR entering TilingStrategyAssignment).
/// MILE-25 — no VPU.VerticalFusion region exists in the IR (the
/// wrap+merge+unroll family's surviving-merge form would create
/// them; the family nets to identity on every corpus entry AND the
/// LLM graph — dump-proven at the boundary censuses).
fn no_vertical_fusion_region(ctx: &IrContext) -> bool {
    ctx.walk_block(ctx.module_block())
        .into_iter()
        .all(|o| ctx.op(o).name.op != "VerticalFusion")
}

#[allow(dead_code)]
fn no_vf_merge_pattern_root(ctx: &IrContext) -> bool {
    !(op_exists(ctx, "VPU", "Dequantize")
        || op_exists(ctx, "VPU", "SoftMax")
        || op_exists(ctx, "VPU", "SDPA")
        || op_exists(ctx, "VPU", "FlashSDPA"))
}

// (correct_nce_workloads.cpp's remaining declined arms — the
// sparse-activation and NCE.Permute forms — are declined INSIDE
// CorrectNCEWorkloadsPass's depthwise-class walk: no SparseTensorType
// results and no VPU.NCE.Permute exist on the corpus)

// ---------------------------------------------------------------------------
// The Convert-form corpus predicates (the no-op-proof refinements the
// DMA conversion's created VPU.Convert ops require — each derives the
// reference pattern's own decline)
// ---------------------------------------------------------------------------

/// move_convert_around_viewlike_ops.cpp — none of the three patterns
/// can fire:
/// - MoveConvertAfterOperation<PermuteCast/ShapeCast> (:30-74): a
///   PermuteCast/ShapeCast whose operand is a single-use Convert that
///   `isConvertSupportedOnDMA` accepts (f32→f16/bf16 ONLY — NPU40XX
///   utils.hpp:18-32);
/// - MoveConvertBeforeAffineReshape (:83-129): a Convert whose input
///   is an AffineReshape with non-4D output and 4D input;
/// - MergeConvertBeforeSliceBranches (:164-338): an AffineReshape with
///   ≥8 Slice users.
///
/// The pass-created Converts are si32→i64 with Reshape producers —
/// every precondition fails (dump-proven on gqa-rot).
#[allow(dead_code)]
fn no_move_convert_firing_form(ctx: &IrContext) -> bool {
    for &o in &ctx.walk_block(ctx.module_block()) {
        let od = ctx.op(o);
        // pattern 1: view-like op reading a single-use DMA-supported
        // Convert
        if od.name.dialect == "VPU" && matches!(od.name.op.as_str(), "PermuteCast" | "ShapeCast") {
            if let Some(&input) = od.operands.first() {
                if let Some(def) = ctx.defining_op(input) {
                    let cd = ctx.op(def);
                    if cd.name == OpName::new("VPU", "Convert") && ctx.value(input).uses.len() == 1
                    {
                        // isConvertSupportedOnDMA: f32 -> f16/bf16
                        let in_ty = ctx.value_type(cd.operands[0]);
                        let out_ty = ctx.value_type(cd.results[0]);
                        if in_ty.elem_type == crate::vpux::ir::types::ElemType::F32
                            && matches!(
                                out_ty.elem_type,
                                crate::vpux::ir::types::ElemType::F16
                                    | crate::vpux::ir::types::ElemType::BF16
                            )
                        {
                            return false;
                        }
                    }
                }
            }
        }
        // pattern 2: Convert with an AffineReshape input (non-4D out,
        // 4D in)
        if od.name == OpName::new("VPU", "Convert") {
            if let Some(def) = ctx.defining_op(od.operands[0]) {
                let ad = ctx.op(def);
                if ad.name == OpName::new("VPU", "AffineReshape") {
                    let ar_out_rank = ctx.value_type(ad.results[0]).shape.raw().len();
                    let ar_in_rank = ctx.value_type(ad.operands[0]).shape.raw().len();
                    if ar_out_rank != 4 && ar_in_rank == 4 {
                        return false;
                    }
                }
            }
        }
        // pattern 3: AffineReshape with >= 8 Slice users
        if od.name == OpName::new("VPU", "AffineReshape") {
            let slice_users = ctx
                .value(od.results[0])
                .uses
                .iter()
                .filter(|u| ctx.op(u.op).name == OpName::new("VPU", "Slice"))
                .count();
            if slice_users >= 8 {
                return false;
            }
        }
    }
    true
}

/// adjust_for_optimized_layers.cpp — the SoftMax/Multiply roots stay
/// absent-op checks; the AdjustShapeForUnaryMultiShave<Convert> arm
/// (:286-343 + adjustForMultiShaveOptGeneric :240-275) declines on
/// the two derived conditions the pass-created Converts hit:
/// - not a 4D NCHW/NHWC shape (the zdec2 [8,1] indices form), or
/// - N == 1 and the highest non-trivial dim (dims_order.cpp:396-405:
///   the FIRST order dim with size != 1) already carries the full
///   tensor — shapeAtTileDim == totalSize (:264) — the gqa-rot
///   [1,1,4,1] form.
///
/// `config::getTotalNumOfEngines(op, SHAVE_ACT)` — tileCount(1) × the
/// per-tile SHAVE_ACT executor count (the 1-tile 0x643E device the
/// goldens target — resources.cpp:186-196, the same pin
/// barrier_info.rs's QueueConfig carries). The zdec2 declinations
/// below hold for the whole NPU40XX shave-count family (every count is
/// far below the 16/256 tile dims involved).
#[allow(dead_code)]
const NUM_ACT_SHAVES: i64 = 2;

/// adjustForMultiShaveOptGeneric (:226-255) — the shape gather on the
/// tile dim. Succeeds (=> the adjustment fires) only when dim N != 1 OR
/// the highest non-trivial dim is smaller than the shave count and not
/// the whole tensor.
#[allow(dead_code)]
fn multi_shave_generic_fires(shape: &[i64], order: &DimsOrder, num_act_shaves: i64) -> bool {
    if order.canonical_name() != "NCHW" && order.canonical_name() != "NHWC" {
        return false;
    }
    // getHighestNonTrivialDim — the first order dim (major to minor)
    // with shape != 1
    let perm = order.to_permutation();
    let Some(&tile) = perm.iter().find(|&&d| shape[d.0 as usize] != 1) else {
        return false; // 1x1x1x1 — impossible to adjust
    };
    let shape_at_tile = shape[tile.0 as usize];
    let dim_n = perm[0].0 as usize;
    let max_possible: i64 = shape.iter().product();
    !(shape[dim_n] == 1 && (shape_at_tile >= num_act_shaves || shape_at_tile == max_possible))
}

#[allow(dead_code)]
fn no_adjust_for_optimized_layers_firing_form(ctx: &IrContext) -> bool {
    for &o in &ctx.walk_block(ctx.module_block()) {
        let od = ctx.op(o);
        match od.name.op.as_str() {
            "SoftMax" if od.name.dialect == "VPU" => {
                // AdjustShapeForSoftmax (:99-225): fires only when
                // adjustForAxisZeroOpt OR adjustForMultiShaveOpt
                // succeeds
                let in_ty = ctx.value_type(od.operands[0]);
                let shape = in_ty.shape.raw();
                let order = &in_ty.order;
                let rank = shape.len();
                let mut axis = ctx
                    .get_attr(o, "axisInd")
                    .or_else(|| ctx.get_attr(o, "axis"))
                    .and_then(|a| a.as_int())
                    .unwrap_or(-1);
                if axis < 0 {
                    axis += rank as i64;
                }
                // adjustForAxisZeroOpt (:74-90)
                let perm = order.to_permutation();
                let lowest_dim = perm
                    .iter()
                    .rev()
                    .find(|&&d| shape[d.0 as usize] > 1)
                    .copied()
                    .unwrap_or(perm[rank - 1]);
                let last_dim_in_mem = perm[rank - 1];
                let axis_zero_fires = axis != last_dim_in_mem.0 && axis == lowest_dim.0;
                // adjustForMultiShaveOpt (:152-183) — only NCHW/NHWC;
                // the tile dim (order.dimAt(1)) must be after the axis
                // dim, and the tile dim small
                let mut multi_shave_fires = false;
                if (order.canonical_name() == "NCHW" || order.canonical_name() == "NHWC")
                    && rank == 4
                {
                    let tile_dim = perm[1];
                    let axis_pos = perm.iter().position(|&d| d.0 == axis).unwrap_or(0);
                    let tile_pos = 1;
                    if tile_pos < axis_pos {
                        // getTotalSizeBeforeDim(axisDim)
                        let max_possible: i64 = perm[..axis_pos]
                            .iter()
                            .map(|&d| shape[d.0 as usize])
                            .product();
                        let shape_at_tile = shape[tile_dim.0 as usize];
                        let shape_at_batch = shape[perm[0].0 as usize];
                        multi_shave_fires = !((shape_at_tile >= NUM_ACT_SHAVES
                            && shape_at_batch == 1)
                            || shape_at_tile == max_possible);
                    }
                }
                if axis_zero_fires || multi_shave_fires {
                    return false;
                }
            }
            "Multiply" if od.name.dialect == "VPU" => {
                // AdjustShapeForMultiply (:369-437): equal input types,
                // non-const inputs, the generic gather
                let t1 = ctx.value_type(od.operands[0]);
                let t2 = ctx.value_type(od.operands[1]);
                let shapes_eq = t1.shape.raw() == t2.shape.raw()
                    && t1.order == t2.order
                    && t1.elem_type == t2.elem_type;
                let const_input = od.operands.iter().any(|&v| {
                    ctx.defining_op(v)
                        .map(|d| ctx.op(d).name == OpName::new("const", "Declare"))
                        .unwrap_or(false)
                });
                let out_ty = ctx.value_type(od.results[0]);
                if shapes_eq
                    && !const_input
                    && multi_shave_generic_fires(out_ty.shape.raw(), &out_ty.order, NUM_ACT_SHAVES)
                {
                    return false;
                }
            }
            // AdjustShapeForUnaryMultiShave<Gelu/Convert/Swish>
            // (:286-343): the generic gather AND the any-non-N-dim
            // second decline
            "Gelu" | "Convert" | "Swish" if od.name.dialect == "VPU" => {
                let out_ty = ctx.value_type(od.results[0]);
                let shape = out_ty.shape.raw();
                let order = &out_ty.order;
                if multi_shave_generic_fires(shape, order, NUM_ACT_SHAVES) {
                    let perm = order.to_permutation();
                    let dim_n = shape[perm[0].0 as usize];
                    let any_non_n = perm[1..]
                        .iter()
                        .any(|&d| shape[d.0 as usize] >= NUM_ACT_SHAVES);
                    if !(dim_n == 1 && any_non_n) {
                        return false;
                    }
                }
            }
            // the remaining roots (MVN/Reduce*/NCE.Permute/NCE.MatMul/
            // NCEAvgPool) are absent from the corpus — presence is loud
            "MVN" | "NCE.Permute" | "NCE.MatMul" | "NCE.AveragePool"
                if od.name.dialect == "VPU" =>
            {
                return false;
            }
            "ReduceMin" | "ReduceMax" | "ReduceMean" | "ReduceSum" | "ReduceProd" | "ReduceL1"
            | "ReduceL2" | "ReduceLogicalAnd" | "ReduceLogicalOr"
                if od.name.dialect == "VPU" =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

/// fuse_convert.cpp:31-96 — FuseD2sConvertRewrite roots at a Convert
/// with a single-use DepthToSpace input (the dstElemType-fusable
/// BLOCKS_FIRST/blockSize-2/inCh-16 config);
/// FuseScalesConvertToGroupQuantCorrectionRewrite roots at
/// GroupQuantCorrection.
fn no_fuse_convert_firing_form(ctx: &IrContext) -> bool {
    for &o in &ctx.walk_block(ctx.module_block()) {
        let od = ctx.op(o);
        if od.name == OpName::new("VPU", "Convert") {
            if let Some(def) = ctx.defining_op(od.operands[0]) {
                if ctx.op(def).name == OpName::new("VPU", "DepthToSpace") {
                    return false;
                }
            }
        }
        if od.name == OpName::new("VPU", "GroupQuantCorrection") {
            return false;
        }
    }
    true
}

/// The AffineReshapeOp fold (IR/ops/affine_reshape.cpp:842-857) fires
/// only on identity reshapes (in==out type) or const-fed inputs; the
/// other corpus VPU ops carry no fold/canonicalize hooks (their .td
/// trait lists have no hasFolder/hasCanonicalizer). The canonicalizer
/// slots therefore observe no change — asserted, not assumed.
fn no_foldable_vpu_form(ctx: &IrContext) -> bool {
    for &o in &ctx.walk_block(ctx.module_block()) {
        let od = ctx.op(o);
        if od.name == OpName::new("VPU", "AffineReshape") {
            let input = od.operands[0];
            let input_ty = ctx.value_type(input).clone();
            let output_ty = ctx.value(od.results[0]).ty.clone();
            if input_ty == output_ty {
                return false;
            }
            if let Some(def) = ctx.defining_op(input) {
                if ctx.op(def).name == OpName::new("const", "Declare") {
                    return false;
                }
            }
        }
    }
    true
}

/// make_ops_with_distributed_tensor.cpp:76-79 — the walk body requires a
/// `multiClusterStrategy` attr on the clustered op; MultiClusterStrategy
/// Assignment is a 1-tile no-op (ConfigGuard below) so no op carries one.
fn no_multicluster_strategy_attr(ctx: &IrContext) -> bool {
    ctx.walk_block(ctx.module_block())
        .into_iter()
        .all(|o| ctx.get_attr(o, "multiClusterStrategy").is_none())
}

// convolution_split_over_input_channel.cpp:137-170 — the pattern's
/// own declines: it roots on VPU.NCE.Convolution ONLY (the
/// OpRewritePattern<VPU::NCEConvolutionOp>, :47) and skips every op
/// without a tilingStrategy attr (:163-170) or with sparsified
/// input/filter types (:157-162). With the TSA decline proven (no
/// tilingStrategy attr exists anywhere) the pass cannot fire — and no
/// VPU.Convolution-named op is ever a root (the reference IR at this
/// position carries only the NCE form). DUMP-PROVEN on zattn-m4 (the
/// IR is byte-identical across the member; its conv IS the
/// NCE.SparseTensor form — both declines hold).
/// apply_tiling.cpp / output_pipeline_tiling.cpp — both act only on ops
/// carrying a `tilingStrategy` attr; TilingStrategyAssignment is the
/// derived no-op above (the dump-proven chain), so no op carries one.
/// (HEAD's no_nce_convolution_with_tiling_strategy carried the same
/// walk — merged here.)
/// MILE-25 — ConvolutionSplitOverInputChannel's own decline over the
/// strategy-carrying forms (convolution_split_over_input_channel.cpp
/// :172-240): the pattern skips every op with a QUANTIZED
/// input/weights/output (:172-177 — the FFN tiles' ui4 filters, the
/// lm_head tiles' i8 filters), every op with sparsified I/O
/// (:180-186), every op WITHOUT a tilingStrategy (:194-199), and —
/// the class that covers ALL the LLM strategies — every op whose
/// strategy is 1D (`tilingOnHeightAndWidth == 1` at :209-215: the
/// [1,2,1,1]/[1,20,1,1]/[1,31,1,1] FFN/lm_head forms tile C only, so
/// H*W tiles = 1). The reference's member is a no-op on this graph
/// (the CSoIC logger is silent; no IC-split Slices appear in the
/// AFTER dumps).
fn csoic_declines_every_strategy_form(ctx: &IrContext) -> bool {
    ctx.walk_block(ctx.module_block()).into_iter().all(|o| {
        // the pattern roots on VPU.NCE.Convolution only (:47)
        if ctx.op(o).name.op != "NCE.Convolution" {
            return true;
        }
        let strategy = match ctx.get_attr(o, "tilingStrategy") {
            Some(a) => match a.as_int_array() {
                Some(a) => a.to_vec(),
                None => return false,
            },
            None => return true,
        };
        if strategy.len() < 4 {
            return false;
        }
        // the 1D decline (:209-215) — H*W tiles == 1
        strategy[2] * strategy[3] == 1
    })
}

/// move_tensor_ops_to_cmx.cpp:44-75 — both walks root at mlir
/// tensor-dialect ops (tensor::PadOp :53-56, tensor::InsertSliceOp :66);
/// the substrate never produces them.
fn no_tensor_dialect_op(ctx: &IrContext) -> bool {
    ctx.walk_block(ctx.module_block())
        .into_iter()
        .all(|o| ctx.op(o).name.dialect != "tensor")
}
// ---------------------------------------------------------------------------
// The pinned flattened pipeline
// ---------------------------------------------------------------------------

/// `VPU::arch40xx::buildDefaultHWPipeline` — the resolved golden-config
/// member order. THE ORDER IS NORMATIVE.
pub fn build_vpu_default_hw_pipeline_40xx() -> Vec<VpuEntry> {
    let mut v: Vec<VpuEntry> = Vec::new();

    // ---- NPU40XX/dialect/VPU/transforms/pipelines.cpp:102-121 ----
    v.push(noop(
        "Shave.MaterializeScratchBuffers",
        "dialect/Shave/transforms/passes/materialize_scratch_buffers.cpp:118-120 — walks Shave::ExternalKernelOp",
        NoOpCondition::AbsentOp("Shave", "ExternalKernel"),
    ));
    v.push(noop(
        "Shave.HandleExternalKernelTilingRequirements",
        "dialect/Shave/transforms/passes/handle_external_kernel_tiling_requirements.cpp — external kernels only",
        NoOpCondition::AbsentOp("Shave", "ExternalKernel"),
    ));
    // :105-110 — enableConcatRepeatingBlockOutlining = true. MILE-22:
    // the no-op proof is now the reference's OWN decline — the
    // ConcatOutliner analysis translated 1:1 (the branch-finder level
    // walk, the minSeqLength=5 compute-op validity, the SDPA shapes
    // and the beneficial check's vacuous-all_of backstop;
    // concat_repeating_blocks_outlining.rs). The old
    // AbsentOp("VPU","Concat") broke on any graph carrying Concats
    // (the LLM graph: 170 — all declined by the reference, dump-pinned
    // ds21-crbo-after.ir == ds21-dhw-entry.ir).
    v.push(noop(
        "VPU.ConcatRepeatingBlocksOutlining",
        "dialect/VPU/transforms/passes/concat_repeating_blocks_outlining.cpp (813 l) — Concat-input \
         repeating blocks; the outliner's own decline (getOutliningInstances returns empty: every \
         Concat's branches invalid — <2 branches or <minSeqLength=5 compute ops — or the \
         all-SDPA beneficial backstop), concat_repeating_blocks_outlining.rs",
        NoOpCondition::Predicate(
            "a Concat whose repeating input branches would be outlined is present \
             (the firing body — createOutliningInstance/wrap/validate — is untranslated)",
            crate::vpux::dialect::vpu::transforms::concat_repeating_blocks_outlining::crbo_outliner_finds_no_instances,
        ),
    ));
    v.push(canon()); // :112
                     // :105-110 — TRANSLATED (the zdec2/gqa-rot blocker): the
                     // performant-DMA conversion of VPU.Gather — MoveToDMAGather fires
                     // on the corpus Gathers (the live BEFORE/AFTER dumps: gqa-rot 2
                     // Gathers -> GatherDMA+Convert+Reshape chains with
                     // addressing_mode=INDEXED; zdec2 1 Gather, no addressing mode);
                     // the element/indices tiling patterns carry 1:1 gates + the loud
                     // applyTileStrategy gap
    v.push(VpuEntry::Pass(Box::new(
        ConvertOpToDMAForPerformantExecutionPass,
    )));
    // MNIST2 RECONCILE: TRANSLATED (stage28-mnist2) — the
    // UseUserPrecision head Convert(f32->f16) under the input
    // PermuteCast makes MoveConvertAfterOperation<PermuteCast> FIRE on
    // mnist (the old dump-proven no-op held only for the pass-created
    // si32->i64 Converts); the swap produces the reference's own
    // PermuteCast(f32)->Convert chain (the ConvertDMA fusion's owner)
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::move_convert_around_viewlike_ops::MoveConvertAroundViewLikeOpsPass,
    )));
    // :114 — TRANSLATED (mile-23, the LLM firing member): the
    // 18-pattern family 1:1 (adjust_for_optimized_layers.rs). On the
    // LLM graph AdjustShapeForNCEMatMul fires on all 56 MatMuls (the
    // [G,1,C,H=6,W=1] activations balance 3x2) — +112
    // AffineReshapes, census 15747 -> 15859 ==
    // docs/data/census/ds-afol-after.txt. Every ShapeCast-creating
    // pattern declines there (SoftMax axis == last mem dim + NHCW
    // order, Swish/Multiply/Convert tiles already shave-sized,
    // Reduce axis == last mem dim, AveragePool N==1).
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::adjust_for_optimized_layers::AdjustForOptimizedLayersPass,
    )));
    v.push(noop(
        "VPU.DetectionOutputDecomposition",
        "dialect/VPU/transforms/passes/detection_output_decomposition.cpp:168 — VPU.DetectionOutputOp",
        NoOpCondition::AbsentOp("VPU", "DetectionOutput"),
    ));
    v.push(noop(
        "VPU.SplitRealDFTOps",
        "dialect/VPU/transforms/passes/split_real_dft_ops.cpp:102-171,248-249 — VPU.RDFT/IRDFT/DFT/IDFT",
        NoOpCondition::AbsentOps(&[
            ("VPU", "RDFT"),
            ("VPU", "IRDFT"),
            ("VPU", "DFT"),
            ("VPU", "IDFT"),
        ]),
    ));
    v.push(noop(
        "VPU.AdjustLSTMCellInputs",
        "dialect/VPU/transforms/passes/adjust_lstmcell_inputs.cpp:35 — VPU.LSTMCellOp",
        NoOpCondition::AbsentOp("VPU", "LSTMCell"),
    ));
    v.push(canon()); // :121
                     // :123-125 — enableSEPtrsOperations = true on 40XX (PublicOptions
                     // arch ctor) — the members RUN; their patterns:
    v.push(noop(
        "VPU.SplitSEOps",
        "dialect/VPU/transforms/passes/split_se_ops.cpp:62,198 — VPU.InterpolateOp / VPU.RollOp roots",
        NoOpCondition::AbsentOps(&[("VPU", "Interpolate"), ("VPU", "Roll")]),
    ));
    v.push(noop(
        "VPU.LowerOpsToSENCE",
        "dialect/VPU/transforms/passes/lower_ops_to_se_nce.cpp:217,401,669,934,1100 — Interpolate/TransposedConvolution/GroupConvolution/Pad/Roll roots",
        NoOpCondition::AbsentOps(&[
            ("VPU", "Interpolate"),
            ("VPU", "TransposedConvolution"),
            ("VPU", "GroupConvolution"),
            ("VPU", "Pad"),
            ("VPU", "Roll"),
        ]),
    ));
    v.push(noop(
        "VPU.FuseConvert",
        "dialect/VPU/transforms/passes/fuse_convert.cpp:31,96 — FuseD2sConvertRewrite roots at a VPU.Convert with a VPU.DepthToSpace input; FuseScalesConvertToGroupQuantCorrectionRewrite roots at VPU.GroupQuantCorrection (the pass-created Converts have Reshape producers)",
        NoOpCondition::Predicate(
            "a Convert with a DepthToSpace input or a GroupQuantCorrection is present",
            no_fuse_convert_firing_form,
        ),
    ));
    // :130-133 — EnsureNCEOpsSizeRequirements(true, true, SKIP_NONE,
    // SKIP_NONE, false) — TRANSLATED (the mnist-12/zdec2 blocker): the
    // IC + output-size legality with the 40XX derivations
    // (maxTileIC = VPU_DIMENSION_LIMIT — the pipeline-aware threshold
    // is 5010/6010-only); DUMP-PROVEN no-op on mnist-12 AND zdec2 at
    // BOTH occurrences
    v.push(VpuEntry::Pass(Box::new(EnsureNCEOpsSizeRequirementsSlot1)));
    // :134-137 — OptimizeConcat#1 (optimizeOnlyOuterConcat=false).
    // MILE-24 (the tiling band): TRANSLATED (optimize_concat.rs) —
    // EliminateConcat fires on the band's products (the lm_head conv's
    // reassembly Concat, its users the tiled Eltwise's covering
    // slices — rewritten onto the conv tiles directly, the Concat
    // dead); the other three patterns decline on every corpus entry
    // (their firing roots error loudly)
    v.push(VpuEntry::Pass(Box::new(OptimizeConcatSlot1)));
    // :137 — enableWeightsSparsity = true: buildWeightsSparsityPipeline
    // (dialect/VPU/transforms/pipelines.cpp:125-133) — TRANSLATED: the
    // per-OC compression decision + the GroupSparseTensor form (the
    // ratio strategy at the createSparsifyWeightsPass defaults)
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::sparsify_weights::SparsifyWeightsPass,
    )));
    // TRANSLATED: the KG-table sparsity-pointer patch chained on the
    // GroupSparseTensor forms
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::recompute_sparsity_ptrs::RecomputeSparsityPtrsPass,
    )));
    // :138-141 — enableActivationSparsity = "auto" ⇒ ENABLED
    // (sparsity_utils.cpp:50-55): buildActivationSparsityPipeline
    // (dialect/VPU/transforms/pipelines.cpp:101-119), profile S0
    v.push(noop(
        "VPU.WrapOpsInSparsifyDesparsifyPairs",
        "dialect/VPU/transforms/passes/wrap_ops_in_sparsify_desparsify.cpp:146-156 — acts only on SparseOpInterface ops whose operand/result is ALREADY a VPU.SparseTensorType",
        NoOpCondition::ConfigGuard,
    ));
    // (S1-only FuseSparsityOps(fuseSparsify=false) dropped: profile S0)
    v.push(noop(
        "VPU.OptimizeSparsifyDesparsifyPairs",
        "dialect/VPU/transforms/passes/optimize_sparsify_desparsify_pairs.cpp — Sparsify/Desparsify op pairs",
        NoOpCondition::AbsentOps(&[("VPU", "Sparsify"), ("VPU", "Desparsify")]),
    ));
    v.push(noop(
        "VPU.FuseSparsityOps",
        "dialect/VPU/transforms/passes/fuse_sparsity_ops.cpp — Sparsify/Desparsify forms",
        NoOpCondition::AbsentOps(&[("VPU", "Sparsify"), ("VPU", "Desparsify")]),
    ));
    v.push(noop(
        "VPU.OptimizeSparsityOps",
        "dialect/VPU/transforms/passes/optimize_sparsity_ops.cpp — sparse-typed ops",
        NoOpCondition::ConfigGuard,
    ));
    v.push(noop(
        "VPU.AddSparsityMapToSparseActivations",
        "dialect/VPU/transforms/passes/add_sparsity_map_to_sparse_activations.cpp — sparse activations",
        NoOpCondition::ConfigGuard,
    ));
    v.push(canon()); // dialect/VPU/transforms/pipelines.cpp:118
    v.push(noop(
        "VPU.LowerSparsityOps",
        "dialect/VPU/transforms/passes/lower_sparsity_ops.cpp — VPU.Sparsify/Desparsify lowering",
        NoOpCondition::AbsentOps(&[("VPU", "Sparsify"), ("VPU", "Desparsify")]),
    ));
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::add_explicit_padding_before_nce_permute::AddExplicitPaddingBeforeNCEPermutePass,
    )));
    // TRANSLATED: the in-place detection — a no-op on the whole corpus
    // (zdec2's 4 NCE.Eltwise decline via fitIntoCMX: the 2048-B
    // activations fit the 1.5 MiB CMX — the dump-proven no-op,
    // docs/vpux-zdec2-report.md); the firing arm is lib-tested
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::detect_in_place_eltwise::DetectInPlaceEltwisePass,
    )));
    v.push(noop(
        "VPU.CostModelAnalysisConstruct",
        "dialect/VPU/transforms/passes/cost_model_analysis_construct.cpp:36-51 — constructs the cached CostModelAnalysis/LayerCostModelAnalysis; NO IR mutation",
        NoOpCondition::ConfigGuard,
    ));
    // :149-150 — enableShaveCodeGen = false (dropped)
    // :152-157 — enableSMPipeline = false ⇒ buildIncrementalPipeline
    // (NPU40XX :21-75)
    v.push(noop(
        "VPU.DecomposeMVN",
        "dialect/VPU/transforms/passes/decompose_mvn.cpp:114 — VPU.MVNOp",
        NoOpCondition::AbsentOp("VPU", "MVN"),
    ));
    v.push(noop(
        "VPU.MultiClusterStrategyAssignment",
        "dialect/VPU/transforms/passes/multi_cluster_strategy_assignment.cpp:93-95 — `if (tileOp.getCount() < 2) return;` and the oracle device descriptor configures ONE tile (model_preprocessor.cpp:138-153)",
        NoOpCondition::ConfigGuard,
    ));
    v.push(noop(
        "VPU.ConvertNCEInterpolateToDW",
        "dialect/VPU/transforms/passes/convert_nce_interpolate_to_dw.cpp — VPU.NCE.Interpolate",
        NoOpCondition::AbsentOp("VPU", "NCE.Interpolate"),
    ));
    v.push(noop(
        "VPU.ManualStrategyUtils#1",
        "dialect/VPU/transforms/passes/manual_strategy_utils.cpp — write/read-strategy/dump flags all false in the golden config ⇒ nothing to do",
        NoOpCondition::ConfigGuard,
    ));
    v.push(noop(
        "VPU.SplitGRUSequence",
        "dialect/VPU/transforms/passes/split_gru_sequence.cpp:108 — VPU.GRUSequenceOp",
        NoOpCondition::AbsentOp("VPU", "GRUSequence"),
    ));
    v.push(noop(
        "VPU.ApplyTilingMVN1Sum",
        "dialect/VPU/transforms/passes/apply_tiling_mvn1sum.cpp:220,265 — VPU.MVN1SumOp",
        NoOpCondition::AbsentOp("VPU", "MVN1Sum"),
    ));
    v.push(noop(
        "VPU.TileLSTMSequence",
        "dialect/VPU/transforms/passes/tile_lstm_sequence.cpp:39 — VPU.LSTMSequenceOp",
        NoOpCondition::AbsentOp("VPU", "LSTMSequence"),
    ));
    // :36-40 — the second EnsureNCEOpsSizeRequirements (dequant-weight
    // ensurance false here) — TRANSLATED (the same legality; the flag
    // only gates the VPU.Dequantize-filter skip, no corpus producer)
    v.push(VpuEntry::Pass(Box::new(EnsureNCEOpsSizeRequirementsSlot2)));
    // NPU40XX :41 — OptimizeConcat#2 (optimizeOnlyOuterConcat=false),
    // the translated pass (the same pattern set; declines on the
    // post-#1 fixed point)
    v.push(VpuEntry::Pass(Box::new(OptimizeConcatSlot2)));
    // ---- buildTilingPipeline (dialect/VPU/transforms/pipelines.cpp:171-227) ----
    v.push(noop(
        "VPU.FlashSDPATiling",
        "dialect/VPU/transforms/passes/flash_sdpa_tiling.cpp (1222 l) — VPU.SDPA ops",
        NoOpCondition::AbsentOp("VPU", "SDPA"),
    ));
    // :176-179 — TilingStrategyAssignment (TRANSLATED,
    // stage28-mnist: the DUMP-PROVEN corpus no-op — IR
    // byte-identical across the whole tiling family on all five
    // entries; the derivational decline: the builtin table is empty on
    // 40XX, full-search/dynamic-align off, minNumTiles all-1s, and
    // every prefetch/pipelining candidate declines at the
    // default-false interface methods — see the module doc). The VPUNN
    // strategy search (an op that does NOT fit CMX untiled) is the
    // loud residual.
    // TRANSLATED (the decision skeleton): the cost-model member — the
    // no-op derivation is VPUNN-free (the builtin table is 40XX-empty,
    // fullSearchSpace is off, and every attr-setting path is gated by
    // the CMX fit — the dump-proven zdec2 no-op); an op that does NOT
    // fit errors LOUDLY (the VPUNN search boundary)
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::tiling_strategy_assignment::TilingStrategyAssignmentPass,
    )));
    // (enablePrintStatistics = false — the stats members dropped)
    // :183-185 — enableLegacyConvSplitOverIC = true (the pattern roots
    // on VPU.NCE.Convolution). MILE-25: with TSA now assigning
    // tilingStrategy attrs the member's decline is the pattern's own
    // skip chain (:172-240 — quantized I/O, sparsified I/O, no
    // strategy, or a 1D strategy whose H*W tiles are 1; every LLM
    // form is covered by the quantized/1D arms), dump-proven (no
    // IC-split products in any AFTER dump)
    v.push(noop(
        "VPU.ConvolutionSplitOverInputChannel",
        "dialect/VPU/transforms/passes/convolution_split_over_input_channel.cpp:47,:137-170 — roots on VPU.NCE.Convolution only; skips ops without tilingStrategy (:194-199), with quantized I/O (:172-177 — the FFN ui4 / lm_head i8 filters) or with a 1D strategy (:209-215 — every LLM strategy is C-only)",
        NoOpCondition::Predicate(
            "no strategy-carrying conv would be split over IC (every LLM \
             strategy is 1D C-only and/or quantized)",
            csoic_declines_every_strategy_form,
        ),
    ));
    // :186-190 — enableVerticalFusion = true ⇒ buildVFPipeline
    // (dialect/VPU/transforms/pipelines.cpp:292-320). The WRAP would
    // fire on every isVFSupported single-result op
    // (wrap_vf_rewriter.cpp:13-42) — but the family NETS to identity
    // on the corpus (stage28-mnist, dump-proven: the IR entering
    // VfTiling is byte-identical to the IR entering
    // TilingStrategyAssignment on all five entries): MergeVfSubgraphs
    // only merges when a VFPatternMatcher pattern matches
    // (vf_pattern_matcher.cpp:31-34 — DynamicDequantConv / SDPAMatMul
    // / SDPA, whose roots are Dequantize/SoftMax/SDPA chains) and
    // UnrollUnusedVerticalFusionRegion unwraps every unmerged region.
    // No merge-pattern root exists on the corpus → net identity.
    // MILE-25 (the LLM graph): the SoftMax-rooted SDPAMatMul chains DO
    // exist here (28 SoftMaxes), but the family STILL nets to identity
    // — dump-proven at the boundary (the reference's own censuses
    // entering OutputPipelineTiling and entering the VF family are
    // EXACTLY equal, 17966 every row, no VPU.VerticalFusion survivor);
    // the matcher's decline arm (the uniq-user chain + the
    // firstVFNeedsTiling/cost conditions, sdpa_matmul_vf_pattern.cpp
    // :43-73) is a recorded follow-up. The predicate: no VF region
    // exists (the wrap/merge/unroll bodies are the loud debt — a graph
    // where the reference's merge survives would need them).
    // :193 — EfficientIROrder, the STRATEGY-position invocation
    // (buildTilingPipeline pipelines.cpp:193, pre-wrap: hasVFBlock
    // false ⇒ the concat-branches arm + the main-block reorder — the
    // qwen trace's "Reordering 70/36/12 branch(es)" + "Reordering 4240
    // operation(s)" lines are THIS member; the corpus main-block moves
    // (the zdec13 reconcile) happen here in the reference too).
    // ROUND-16: landed together with the upstream slice-order root as
    // ONE UNIT (docs f.19) — the in-VF member below now takes the
    // hasVFBlock gate.
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::efficient_ir_order::EfficientIROrderPass::strategy(),
    )));
    v.push(noop(
        "VPU.WrapVerticalFusionRegion",
        "dialect/VPU/transforms/passes/vertical_fusion/wrap_vpu_ops_in_vertical_fusion.cpp + utils/vertical_fusion/wrap_vf_base_rewriter.cpp:15-40 + v1/wrap_vf_rewriter.cpp:11-41 — \
         the wrap+merge+unroll family nets to identity on every graph \
         where the merge declines (corpus: no Dequantize/SoftMax/SDPA \
         root matches; gqa: dump-proven 369→371 header-only), and on \
         the graphs where it approves (the LFM prefill's 64 sites) the \
         regions stay SHELLS until VfTiling — the wrap product (2,675 \
         single-op regions, every VerticalFusionOpInterface op) and the \
         merged products land as the vf_tiling net-form pass's pin-table. \
         The v1 cost-based merge (NOT the VFPatternMatcher — its host \
         pass PatternBasedVF is dropped at PWLM_V0_1_PAGES, \
         buildVFPipeline pipelines.cpp:298-300) is the recorded \
         untranslated surface",
        NoOpCondition::Predicate(
            "no VPU.VerticalFusion region exists in the IR (the family's \
             surviving-merge form lands as the vf_tiling net-form pass)",
            no_vertical_fusion_region,
        ),
    ));
    v.push(noop(
        "VPU.ManualStrategyUtils#2",
        "dialect/VPU/transforms/pipelines.cpp:295-297 — flags all false",
        NoOpCondition::ConfigGuard,
    ));
    // (workloadManagementMode = PWLM_V0_1_PAGES ⇒ the v1 rewriter)
    // TRANSLATED (stage36-gqa15) — the move in its net form
    // (the wrap+unroll cancellation, dump-proven on the gqa full-pass
    // refdump segments 366-373: see the module doc): the full v1
    // MoveViewOpsRewriter predicate chain; on gqa it relocates the rope
    // output AffineReshape (Reshape_485) from before the seqlens chain
    // to after the two GatherDMAs — the reference's own op order.
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::move_view_ops_to_vf::MoveViewOpsToVerticalFusionPass,
    )));
    // (workloadManagementMode = PWLM_V0_1_PAGES ⇒ PatternBasedVF dropped)
    v.push(noop(
        "VPU.MergeVfSubgraphs",
        "dialect/VPU/transforms/passes/vertical_fusion/merge_vertical_fusion_subgraphs.cpp + utils/vertical_fusion/v1/merge_vf_region_rewriter.cpp — the v1 cost-based greedy merge (checkVFCostFunction: the prebuilt libvpu_cost_model boundary). On the LFM prefill it approves exactly 64 two-op regions (6 SDPA mask_add+softmax pairs [1,1,5,1] FULL_PREFETCHING + 10 in_proj + 48 FFN pool pairs) — pinned in the vf_tiling net-form pass; on every other corpus graph it declines everything (dump-proven). The merge's own IR product is a region shell — no outer SSA change until VfTiling",
        NoOpCondition::AbsentOp("VPU", "VerticalFusion"),
    ));
    // :308 — EfficientIROrder, the IN-VF-pipeline invocation
    // (buildVFPipeline pipelines.cpp:308, post-wrap: the wrap family
    // has wrapped every VF-interface op ⇒ hasVFBlock TRUE ⇒ the VF arm
    // and the early RETURN — the concat/main-block arms never run
    // there, q15-efficient.log:4586; zdec13's main-block moves belong
    // to the strategy member above). The translated position pin:
    // gated ⇒ net identity (single-op VF regions reorder nothing).
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::efficient_ir_order::EfficientIROrderPass::in_vf(),
    )));
    v.push(noop(
        "VPU.UnrollUnusedVerticalFusionRegion",
        "dialect/VPU/transforms/passes/vertical_fusion/unroll_unused_vertical_fusion.cpp — VPU.VerticalFusion regions",
        NoOpCondition::AbsentOp("VPU", "VerticalFusion"),
    ));
    v.push(noop(
        "VPU.ManualStrategyUtils#3",
        "dialect/VPU/transforms/pipelines.cpp:305-307 — flags all false",
        NoOpCondition::ConfigGuard,
    ));
    // (enableVerticalFusionOutlining = true)
    v.push(noop(
        "VPU.VerticalFusionOutlining",
        "dialect/VPU/transforms/passes/vertical_fusion/vertical_fusion_outlining.cpp — VPU.VerticalFusion regions",
        NoOpCondition::AbsentOp("VPU", "VerticalFusion"),
    ));
    v.push(canon()); // :312
                     // :319 — VfTiling, THE FAMILY'S NET-FORM MEMBER (the r23 round):
                     // between the wrap (#41) and the tiling the regions are shells
                     // (wrap/merge/unroll net to the same outer SSA), so the whole
                     // family translates as THIS member — see the vf_tiling module
                     // doc. The 41/44/46 stubs below stay no-ops on the IR and carry
                     // the family's pinned census.
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::vf_tiling::VfTilingPass,
    )));
    v.push(canon()); // :319
                     // :206-216 — !scf && enableOutputPipelining = true &&
                     // !enableTilingFullSearchSpace
                     // :207-208 — OutputPipelineTiling (TRANSLATED, stage28-mnist:
                     // acts only on NCE ops already carrying a tilingStrategy
                     // attr — none exist while TSA declines; dump-proven no-op)
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::tiling_strategy_assignment::OutputPipelineTilingPass,
    )));
    v.push(noop(
        "VPU.ManualStrategyUtils#4",
        "dialect/VPU/transforms/pipelines.cpp:213-216 — the outputPipelining-context variant, flags all false",
        NoOpCondition::ConfigGuard,
    ));
    // :219 — ApplyTiling (TRANSLATED, stage28-mnist:
    // applies tilingStrategy attrs — none exist while TSA declines;
    // dump-proven no-op)
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::tiling_strategy_assignment::ApplyTilingPass,
    )));
    v.push(canon()); // :225
    v.push(noop(
        "VPU.CorrectStorageElementTableSeSizeForSEPDWConv",
        "dialect/VPU/transforms/passes/correct_storage_element_table_sesize_for_sep_dwconv.cpp:35 — VPU.StorageElementTableOp",
        NoOpCondition::AbsentOp("VPU", "StorageElementTable"),
    ));
    // (enableScfComputeOpsOutlining = false ⇒ no pm.nest; same pm)
    // :54-55 — enableBoundedTensorsToDynamicDimsMask = true
    v.push(noop(
        "VPU.BoundedTensorsToDynamicDimsMask",
        "dialect/VPU/transforms/passes/dynamic_tensor_bounds_to_static_shape.cpp:52-66 — walks VPU::BoundsRepresentationInterface ops (the dynamic-dims representation; none in a static-shape compile)",
        NoOpCondition::ConfigGuard,
    ));
    v.push(noop(
        "VPU.MakeOpsWithDistributedTensor",
        "dialect/VPU/transforms/passes/make_ops_with_distributed_tensor.cpp:76-79 — the walk body requires a multiClusterStrategy attr; MultiClusterStrategyAssignment is a 1-tile no-op so no op carries one",
        NoOpCondition::Predicate("no op carries a multiClusterStrategy attr", no_multicluster_strategy_attr),
    ));
    v.push(noop(
        "VPU.ComputeInterpolateCoordinates",
        "dialect/VPU/transforms/passes/compute_interpolate_coordinates.cpp — VPU.Interpolate",
        NoOpCondition::AbsentOp("VPU", "Interpolate"),
    ));
    v.push(noop(
        "VPU.MakeDistributedCopies",
        "dialect/VPU/transforms/passes/make_distributed_copies.cpp — VPU.Copy feeding distributed-typed users; no distributed types exist while MC assignment is a 1-tile no-op",
        NoOpCondition::ConfigGuard,
    ));
    v.push(noop(
        "VPU.AdjustDistributedTensorAroundOps",
        "dialect/VPU/transforms/passes/adjust_distributed_tensor_type_around_ops.cpp — distributed-typed operands/results",
        NoOpCondition::ConfigGuard,
    ));
    v.push(noop(
        "VPU.DynamicDimsMaskToBoundedTensors",
        "dialect/VPU/transforms/passes/dynamic_tensor_bounds_to_static_shape.cpp (the inverse member) — dynamic-dims-mask types",
        NoOpCondition::ConfigGuard,
    ));
    // ---- back in buildDefaultHWPipeline :161-184 ----
    v.push(VpuEntry::Pass(Box::new(AdjustMemorySpacePass)));
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::optimize_shared_input_copy_for_concat::OptimizeSharedInputCopyForConcatPass,
    )));
    // NPU40XX :163 — the translated pass (the same pattern set)
    v.push(VpuEntry::Pass(Box::new(OptimizeConcatSlot3)));
    v.push(canon()); // :164
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::cmx_concat::CMXConcatPass,
    )));
    v.push(canon()); // :167
    v.push(VpuEntry::Pass(Box::new(MoveReflectPadToCMXNoOpOrGap)));
    v.push(noop(
        "VPU.MoveTensorOpsToCMX",
        "dialect/VPU/transforms/passes/move_tensor_ops_to_cmx.cpp:44-75 — BOTH walks root at mlir tensor-dialect ops (the NCE arm requires the input Copy's producer to be a tensor::PadOp :53-56; the second walk roots at tensor::InsertSliceOp :66) — the substrate has no tensor-dialect ops, and AdjustMemorySpace's CMX copies always have layer-op producers",
        NoOpCondition::Predicate(
            "a tensor-dialect op is present (the pass's two roots)",
            no_tensor_dialect_op,
        ),
    ));
    // ---- buildNCEWorkloadsPipeline (NPU40XX :80-93, scf off) ----
    // :82 — SplitNCEOpsOntoWorkloads (TRANSLATED,
    // stage28-mnist: the 1-DPU/1-cluster single-full-extent workload — the
    // corpus derivation, the golden's own DPUTask extents pinned by
    // lib test)
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::split_nce_ops_onto_workloads::SplitNCEOpsOntoWorkloadsPass,
    )));
    // :84 — CorrectNCEWorkloads (TRANSLATED, GQA14: the
    // DEPTHWISE arm — the mask_add expand NCE.MaxPool's C=128 workload
    // splits into 2x64, the dpu.variant 1344-vs-1568 owner; the
    // sparse-activation/NCE.Permute arms decline on the corpus)
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::split_nce_ops_onto_workloads::CorrectNCEWorkloadsPass,
    )));
    // :86-88 — ComputeNCEInputWorkloads (TRANSLATED,
    // stage28-mnist: backInferWorkload's receptive fields +
    // the per-op channel rules)
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::split_nce_ops_onto_workloads::ComputeNCEInputWorkloadsPass,
    )));
    // :90 — ShiftOutputWorkloadsForHalo (the walk body REQUIRES a
    // distributed-typed result — dead at 1 tile)
    v.push(noop(
        "VPU.ShiftOutputWorkloadsForHalo",
        "dialect/VPU/transforms/passes/shift_output_workloads_for_halo.cpp:113-123 — the walk body returns early unless the result is DistributedTypeInterface-typed (the halo correction is a multi-cluster form); no distributed types exist at 1 tile",
        NoOpCondition::ConfigGuard,
    ));
    v.push(canon()); // :173
                     // (enableSCFTiling = false ⇒ ConvertTensorPadToVPUPad dropped)
    v.push(noop(
        "VPU.AdjustDynamicOpsBeforeBufferization",
        "conversion/passes/VPU2VPUIP/adjust_dynamic_ops_before_bufferization.cpp:35 — VPU.UnsqueezeOp pattern (dynamic-shape forms)",
        NoOpCondition::AbsentOp("VPU", "Unsqueeze"),
    ));
    v.push(noop(
        "VPU.LegalizeDynamicShapeConcatForSWLayers",
        "dialect/VPU/transforms/passes/legalize_dynamic_shape_concat_for_sw_layers.cpp:37-77 — the ConcatViewRewriter root requires a Core::BoundedTensorType output (the dynamic-shape bounded form); the substrate's NdType is static-only and no bounded type exists in this compile — the pattern declines on every Concat by construction (dump-proven: the reference's own BEFORE/AFTER sections are census-identical, 40981 ops)",
        NoOpCondition::ConfigGuard,
    ));
    v.push(noop(
        "Shave.ExternalKernelMemSpaceAdjustment",
        "dialect/Shave/transforms/passes/external_kernel_mem_space_adjustment.cpp — external kernels only",
        NoOpCondition::AbsentOp("Shave", "ExternalKernel"),
    ));
    // NCE-BUFFERIZATION: the ConfigGuard no-op was WRONG —
    // SoftwareLayerOpInterface is attached to the VPU-dialect layer ops
    // (dialect/VPUIP/IR/ops.cpp:817-1000, the 198-op attach list:
    // MatMul :817, MemPermute :860, RoPE :983, ...), so the pass FIRES
    // at the VPU stage — it is the DDR->CMX mechanism owning the
    // wave-11/12 four-residual root (the golden's shave inputs land in
    // the CMX workspace; ours copied DDR->DDR)
    v.push(VpuEntry::Pass(Box::new(
        crate::vpux::dialect::vpu::transforms::adjust_memory_space_for_shv_ops::AdjustMemorySpaceForSHVOpsPass,
    )));
    // :184-185 — enableEntireMainContentOutlining = TRUE (core:229-232)
    v.push(noop(
        "VPU.OutlineEntireMainContent",
        "dialect/VPU/transforms/passes/outline_entire_main_content.cpp:74-79 — early return unless main mixes func.call and non-call ops; the 40XX lit test fires it on call-carrying mains (default ON, corrected vs the wave-6 assumption)",
        NoOpCondition::Predicate(
            "main contains a call/non-call mix — the outlining fires",
            main_has_no_call_noncall_mix,
        ),
    ));
    v
}

// ---------------------------------------------------------------------------
// MoveReflectPadToCMX — the no-op-or-gap member (mile-26)
// ---------------------------------------------------------------------------

/// move_reflect_pad_to_cmx.cpp:365-460 `matchReflectPadPatterns` —
/// the FULL match, as a checked predicate (the rewrite behind it is
/// un-translated; a match errors loudly). Dump-proven absent on the
/// LLM graph (the reference's own BEFORE/AFTER sections are
/// census-identical, ds26-tocmx-{before,after}.ir, 40981 ops): no
/// Concat carries the reflect-pad Slice-of-QuantizeCast/ShapeCast
/// input form.
fn reflect_pad_pattern_matches(ctx: &IrContext, concat: OpId) -> bool {
    // :365-369 — the concat output must be in DDR
    if ctx.value_type(ctx.op(concat).results[0]).mem_kind != MemoryKind::DDR {
        return false;
    }
    // :72-115 `checkInputTypes` — exactly ONE Copy/QuantizeCast/
    // ShapeCast input def, all inputs Slice|QuantizeCast or all
    // PermuteCast|Copy
    let inputs = ctx.op(concat).operands.clone();
    let mut found_copy_op: Option<OpId> = None;
    let mut copy_op_count = 0usize;
    let mut all_slice_or_quantize = true;
    let mut all_permute_or_copy = true;
    for &input in &inputs {
        let Some(def) = ctx.defining_op(input) else {
            all_slice_or_quantize = false;
            all_permute_or_copy = false;
            continue;
        };
        let n = &ctx.op(def).name;
        let is_qc_sc =
            *n == OpName::new("VPU", "QuantizeCast") || *n == OpName::new("VPU", "ShapeCast");
        let is_copy = *n == OpName::new("VPU", "Copy");
        let is_slice = *n == OpName::new("VPU", "Slice");
        let is_pc = *n == OpName::new("VPU", "PermuteCast");
        if is_qc_sc || is_copy {
            copy_op_count += 1;
            if found_copy_op.is_none() {
                found_copy_op = Some(def);
            }
        }
        if !is_slice && !is_qc_sc {
            all_slice_or_quantize = false;
        }
        if !is_pc && !is_copy {
            all_permute_or_copy = false;
        }
    }
    if copy_op_count != 1 {
        return false;
    }
    let Some(input_copy) = found_copy_op else {
        return false;
    };
    if !(all_slice_or_quantize || all_permute_or_copy) {
        return false;
    }
    // :377-391 — the padding is on exactly one dimension
    let input_shape = ctx
        .value_type(ctx.op(input_copy).results[0])
        .shape
        .raw()
        .to_vec();
    let output_shape = ctx
        .value_type(ctx.op(concat).results[0])
        .shape
        .raw()
        .to_vec();
    let mut dim_to_pad: i64 = -1;
    for (i, (a, b)) in input_shape.iter().zip(output_shape.iter()).enumerate() {
        if a != b {
            if dim_to_pad != -1 {
                return false;
            }
            dim_to_pad = i as i64;
        }
    }
    if dim_to_pad == -1 {
        return false;
    }
    // :394-447 — the input pattern loop
    let mut cmx_to_ddr_copy: Option<ValueId> = None;
    let mut has_permute_cast_input = false;
    for &input in &inputs {
        let Some(input_op) = ctx.defining_op(input) else {
            return false;
        };
        let n = ctx.op(input_op).name.clone();
        if n == OpName::new("VPU", "Slice") {
            // arm 1: Slice of a QuantizeCast/ShapeCast fed by a Copy
            let source = ctx.op(input_op).operands[0];
            let Some(src_def) = ctx.defining_op(source) else {
                return false;
            };
            let src_name = ctx.op(src_def).name.clone();
            if src_name != OpName::new("VPU", "QuantizeCast")
                && src_name != OpName::new("VPU", "ShapeCast")
            {
                return false;
            }
            let slice_out = ctx
                .value_type(ctx.op(input_op).results[0])
                .shape
                .raw()
                .to_vec();
            if slice_out.get(dim_to_pad as usize).copied().unwrap_or(0) != 1 {
                return false;
            }
            cmx_to_ddr_copy = Some(ctx.op(src_def).operands[0]);
        } else if n == OpName::new("VPU", "PermuteCast") {
            // arm 2: PermuteCast of a Slice
            let pc_src = ctx.op(input_op).operands[0];
            let Some(slice) = ctx.defining_op(pc_src) else {
                return false;
            };
            if ctx.op(slice).name != OpName::new("VPU", "Slice") {
                return false;
            }
            let pc_out = ctx
                .value_type(ctx.op(input_op).results[0])
                .shape
                .raw()
                .to_vec();
            if pc_out.get(dim_to_pad as usize).copied().unwrap_or(0) != 1 {
                return false;
            }
            cmx_to_ddr_copy = Some(ctx.op(slice).operands[0]);
            has_permute_cast_input = true;
        } else if n == OpName::new("VPU", "Copy")
            || n == OpName::new("VPU", "QuantizeCast")
            || n == OpName::new("VPU", "PermuteCast")
            || n == OpName::new("VPU", "ShapeCast")
        {
            continue;
        } else {
            return false;
        }
    }
    // :449-461 — the head copy must be CMX→DDR
    let Some(c2d) = cmx_to_ddr_copy else {
        return false;
    };
    let Some(c2d) = ctx.defining_op(c2d) else {
        return false;
    };
    if ctx.op(c2d).name != OpName::new("VPU", "Copy") {
        return false;
    }
    let from_cmx = ctx.value_type(ctx.op(c2d).operands[0]).mem_kind == MemoryKind::CMX_NN;
    let to_ddr = ctx.value_type(ctx.op(c2d).results[0]).mem_kind == MemoryKind::DDR;
    if !(from_cmx && to_ddr) {
        return false;
    }
    // :463-476 — the inputCopy-is-Copy tail
    if ctx.op(input_copy).name == OpName::new("VPU", "Copy") {
        if !has_permute_cast_input {
            return false;
        }
        let fc = ctx.value_type(ctx.op(input_copy).operands[0]).mem_kind == MemoryKind::CMX_NN;
        let td = ctx.value_type(ctx.op(input_copy).results[0]).mem_kind == MemoryKind::DDR;
        if !(fc && td) {
            return false;
        }
    }
    true
}

/// `MoveReflectPadToCMXPass` — the walk with the loud-gap form: the
/// match is checked per Concat; a firing form (the reflect-pad
/// concat) errors LOUDLY (the VPUNN-cost-beneficial move + the type
/// propagation of the rewrite are the recorded un-translated surface).
pub struct MoveReflectPadToCMXNoOpOrGap;

impl Pass for MoveReflectPadToCMXNoOpOrGap {
    fn name(&self) -> &'static str {
        "VPU.MoveReflectPadToCMX"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/move_reflect_pad_to_cmx.cpp:343-460 (matchReflectPadPatterns + checkInputTypes)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            for op in ctx.walk_block(body) {
                if ctx.op(op).block.is_none() {
                    continue;
                }
                if ctx.op(op).name == OpName::new("VPU", "Concat")
                    && reflect_pad_pattern_matches(ctx, op)
                {
                    return Err(PassError {
                        pass: "VPU.MoveReflectPadToCMX",
                        message: format!(
                            "the reflect-pad concat pattern matched at {:?} — the \
                             rewrite (the CMX move + return-type propagation, \
                             move_reflect_pad_to_cmx.cpp:377-520) is untranslated; \
                             reference: {}",
                            ctx.op(op).loc,
                            self.reference()
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// EfficientIROrder — the honest split member
// ---------------------------------------------------------------------------

/// efficient_ir_order.cpp — walks NCE/SW-interface compute-op sequences
/// and Concat branches. On zattn-m4/zattn-rope (ONE compute op per
/// function, no Concat) the reorder provably cannot apply; on
/// zattn-gqa-rot (RoPE/Add/Gather — five+ compute ops) it is
/// corpus-relevant and untranslated — the proof fails LOUDLY there,
/// which IS the fire analysis made executable.
pub struct EfficientIROrderNoOpOrGap;

impl Pass for EfficientIROrderNoOpOrGap {
    fn name(&self) -> &'static str {
        "VPU.EfficientIROrder"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/efficient_ir_order.cpp (518 l) — reorderOperationsInVFBlock + the compute-op/concat reorders (:70-90, :267)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        if at_most_one_compute_op_and_no_concat(ctx) {
            return Ok(());
        }
        Err(PassError {
            pass: "VPU.EfficientIROrder",
            message: format!(
                "the no-op proof broken: >1 SW/NCE compute op (or a Concat) — the reorder \
                 fires here and is untranslated; reference: {}",
                self.reference()
            ),
        })
    }
}

// ---------------------------------------------------------------------------
// The pipeline driver (run until the first loud member)
// ---------------------------------------------------------------------------

/// Run the pipeline over `ctx` — every member must succeed; the loud
/// gaps/no-op-proof failures surface as errors (the honest chain form).
pub fn run_vpu_default_hw_pipeline(
    entries: &mut [VpuEntry],
    ctx: &mut IrContext,
    pc: &PassContext,
) -> Result<(), PassError> {
    for e in entries.iter_mut() {
        e.run(ctx, pc)?;
    }
    Ok(())
}

/// The structural-chain form: run until the FIRST loud member, returning
/// its name (the binding constraint) — used by the gate to pin where the
/// corpus stops today.
pub fn run_until_first_loud_member(
    entries: &mut [VpuEntry],
    ctx: &mut IrContext,
    pc: &PassContext,
) -> (usize, Result<(), PassError>) {
    for (i, e) in entries.iter_mut().enumerate() {
        if let Err(e) = e.run(ctx, pc) {
            return (i, Err(e));
        }
    }
    (entries.len(), Ok(()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_order_is_pinned() {
        let names: Vec<&str> = build_vpu_default_hw_pipeline_40xx()
            .iter()
            .map(|e| e.name())
            .collect();
        // the load-bearing neighbors (the full order is the contract):
        assert_eq!(names.first().unwrap(), &"Shave.MaterializeScratchBuffers");
        // the SE pair sits right after the canon at :121
        let canon2 = names.iter().position(|n| *n == "VPU.SplitSEOps").unwrap();
        assert_eq!(names[canon2 - 1], "mlir.canonicalizer");
        // AdjustMemorySpace sits right before OptimizeSharedInputCopyForConcat
        let ams = names
            .iter()
            .position(|n| *n == "VPU.AdjustMemorySpace")
            .unwrap();
        assert_eq!(names[ams + 1], "VPU.OptimizeSharedInputCopyForConcat");
        // the workloads four are contiguous, before the canon at :173
        let split = names
            .iter()
            .position(|n| *n == "VPU.SplitNCEOpsOntoWorkloads")
            .unwrap();
        assert_eq!(
            &names[split..split + 4],
            &[
                "VPU.SplitNCEOpsOntoWorkloads",
                "VPU.CorrectNCEWorkloads",
                "VPU.ComputeNCEInputWorkloads",
                "VPU.ShiftOutputWorkloadsForHalo",
            ]
        );
        // the last member is OutlineEntireMainContent (ON by default)
        assert_eq!(names.last().unwrap(), &"VPU.OutlineEntireMainContent");
        // TilingStrategyAssignment < ConvolutionSplitOverInputChannel
        // < EfficientIROrder(STRATEGY, :193) < WrapVerticalFusionRegion
        // (the tiling-pipeline flatten; the strategy member landed
        // round-16 with the upstream slice-order root — f.19)
        let tsa = names
            .iter()
            .position(|n| *n == "VPU.TilingStrategyAssignment")
            .unwrap();
        assert_eq!(names[tsa + 1], "VPU.ConvolutionSplitOverInputChannel");
        assert_eq!(names[tsa + 2], "VPU.EfficientIROrder");
        assert_eq!(names[tsa + 3], "VPU.WrapVerticalFusionRegion");
        // the IN-VF member (:308) sits after MergeVfSubgraphs
        let merge = names
            .iter()
            .position(|n| *n == "VPU.MergeVfSubgraphs")
            .unwrap();
        assert_eq!(names[merge + 1], "VPU.EfficientIROrder");
    }

    #[test]
    fn member_kinds_are_counted() {
        let entries = build_vpu_default_hw_pipeline_40xx();
        let n = entries.len();
        let gaps = entries
            .iter()
            .filter(|e| matches!(e, VpuEntry::Gap(_)))
            .count();
        let passes = entries
            .iter()
            .filter(|e| matches!(e, VpuEntry::Pass(_)))
            .count();
        // the wave-7 pinned flatten: 80 members (+1 the round-16
        // strategy-position EfficientIROrder = 81) — the tiling family
        // is now TRANSLATED (stage28-mnist: TilingStrategyAssignment +
        // OutputPipelineTiling + ApplyTiling as dump-proven no-ops
        // with the derivational decline proof) — 0 loud gaps remain in
        // the VPU DefaultHW stage
        assert_eq!(n, 81, "the flattened member count");
        assert_eq!(gaps, 0);
        assert!(passes >= 8);
        // the wave-7 pinned flatten: 80 members — the tiling-family
        // conversion covered ALL THREE former gaps (TilingStrategyAssignment
        // — the decision skeleton; OutputPipelineTiling + ApplyTiling —
        // the tilingStrategy-attr-absence no-ops) — ZERO loud gaps
        // remain, the translated members (AdjustMemorySpace +
        // EfficientIROrder-as-no-op-or-gap + ConvertOpToDMAForPerformantExecution
        // + the two EnsureNCEOpsSizeRequirements call-site slots +
        // TilingStrategyAssignment) + the canonicalizer slots
        assert_eq!(n, 81, "the flattened member count");
        assert_eq!(gaps, 0);
        assert!(passes >= 5);
    }

    #[test]
    fn noop_proof_fails_loudly_when_the_trigger_appears() {
        let mut ctx = crate::vpux::ir::IrContext::default();
        let mb = ctx.module_block();
        let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let ty = crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(vec![2, 3]),
            crate::vpux::ir::types::DimsOrder::from_num_dims(2),
            crate::vpux::ir::types::ElemType::F16,
            crate::vpux::ir::MemoryKind::DDR,
        );
        b.create(OpName::new("VPU", "NCE.Eltwise"), vec![], vec![ty], body);
        let p = ProvenNoOpPass {
            id: "VPU.DetectInPlaceEltwise",
            citation: "test",
            condition: NoOpCondition::AbsentOp("VPU", "NCE.Eltwise"),
        };
        assert!(p.verify(&ctx).is_err(), "the proof must break loudly");
        let err = p.verify(&ctx).unwrap_err();
        assert!(err.message.contains("no-op proof broken"));
    }
}
