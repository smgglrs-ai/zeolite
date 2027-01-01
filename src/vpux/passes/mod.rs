//! The pass-manager skeleton with the REFERENCE pipeline order (wave 0
//! scaffold; waves 3-7 fill the passes themselves).
//!
//! The reference compiles through `DefaultHwStrategy::buildPipeline`
//! (pipelines/pipeline_strategies.cpp:45-56), which runs, IN THIS ORDER:
//!
//!   initializePipeline     (compiler init: platform, HW options)
//!   buildDebatcherPipeline (OV batch decomposition)
//!   buildIEPipeline        (IE-dialect passes, per-arch: NPU40XX adds
//!                           forceAttentionDecomposition = true — 40XX has
//!                           no native SDPA, dialect_pipeline_strategy.cpp:57)
//!   buildLowerIE2VPUPipeline
//!   buildVPUPipeline       (the scheduler-facing dialect: allocation,
//!                           sparsity, CMX planning, feasible-memory
//!                           scheduling, workload splitting)
//!   buildLowerVPU2VPUIPPipeline
//!   buildVPUIPPipeline     (per-arch lowering to the target dialect:
//!                           VPUMI40XX register-mapped tasks, ELF emit)
//!
//! HARD RULE (the no-KMD-call-reordering rule's compiler-side analog): the
//! Rust translation runs passes in EXACTLY this order — no pass reordering
//! vs the reference pipeline, even where a reordering looks behavior-
//! preserving. Any pass-sequence change risks a different (still valid but
//! not byte-identical) blob, which fails the byte-equivalence gate.
//!
//! The MLIR substrate decision (docs/vpux-translation.md §3) keeps the
//! pass manager's SHAPE — an operation pass runs over a nesting of
//! OpPassManagers (`pm.nest<mlir::ModuleOp>()`), passes are registered
//! with option structs, a pass instrumentation hook exists — because the
//! reference passes' structure (grab-before/after callbacks, nested pm
//! targets) is load-bearing for 1:1 transcription.

use crate::vpux::ir::{IrContext, OpName};

pub mod adapt_odu_permute;
pub mod adapt_shapes_for_scale_shift;
pub mod adjust_convolution_input_shape;
pub mod adjust_convolution_weights;
pub mod adjust_groupconv_shape;
pub mod adjust_input_shape;
pub mod adjust_layouts;
pub mod adjust_mem_permute_around_op;
pub mod align_dimensions_for_dpu;
pub mod batch_op_processing;
pub mod broadcast_input_for_add;
pub mod canonicalizer;
pub mod const_transforms;
pub mod conversion;
pub mod convert_batched_layer_to_1n;
pub mod convert_bilinear_to_strided_concat_and_conv;
pub mod convert_branches_concat_to_conv;
pub mod convert_broadcast_to_tile;
pub mod convert_fc_to_conv;
pub mod convert_gqa_to_attention_dma;
pub mod convert_groupconv_to_conv;
pub mod convert_grouptransposedconv_to_groupconv;
pub mod convert_grouptransposedconv_to_transposedconv;
pub mod convert_nce_ops_to_4d;
pub mod convert_nearest_to_broadcast_or_strided_concat;
pub mod convert_negative_pad_to_slice;
pub mod convert_non_constant_pad_to_slice_and_concat;
pub mod convert_pad_to_concat;
pub mod convert_paddings_to_floor_mode;
pub mod convert_precision_to_fp;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK A): the
// buildConvertToEfficientOps small conversions — the Split-then-Concat
// round trip that only re-associates dims (pipelines.cpp:488)
pub mod convert_split_concat_to_affinereshape;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 2): the two-Multiply
// associativity rewrite (pipelines.cpp:480 — the reference's own NOTE
// declares it runs after IE.convert-divide-to-multiply)
pub mod reassociate_multiply;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 3): the DepthToSpace/ScaleShift
// swap (pipelines.cpp:505 — the td name SwapD2SAndScaleShift)
pub mod swap_d2s_scale_shift;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 4): the DepthToSpace/ScaleShift
// swap's small sibling — the Pad/Transpose swap (pipelines.cpp:492,
// the td name SwapPadLayer)
pub mod swap_pad;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 5): the GRN -> NormalizeL2
// rewrite (pipelines.cpp:494, the td name convert-grn-to-normalizel2)
pub mod convert_grn_to_normalize_l2;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 6): the Subtract -> Add/DW-conv
// rewrite (pipelines.cpp:482; the cpp kept its historical
// convert_subtract_to_negative_add.cpp filename)
pub mod convert_subtract_to_negative_add;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 1): the Concat-of-Transposes
// swap (pipelines.cpp:483 — the buildConvertToEfficientOps member; the
// pass ALSO runs at buildAdjustLayoutPipeline :226, still a gap there)
pub mod swap_transpose_with_concat;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 2): the option-gated D2S ->
// TransposedConv conversion (pipelines.cpp:501-503;
// enableD2SToTransposedConvConversion defaults TRUE under the NPU40XX
// DefaultHW — the golden-config resolution recorded in the module doc)
pub mod convert_d2s_to_transpose_conv;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 3): the INDEX-mode Reverse ->
// H*W depthwise GroupConvolution rewrite (pipelines.cpp:505 — the
// buildConvertToEfficientOps TAIL member)
pub mod convert_reverse_to_dw_conv;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 4): the GatherElements -> Gather
// pair (pipelines.cpp:480 — the chunked flat-Gather form + the Tile
// pattern)
pub mod convert_gather_elements_to_gather;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 5): the Interpolate/Roll spatial
// transposes (pipelines.cpp:481 — the non-spatial interpolation into
// the H/W frame + the SEPtrs-gated roll transpose + the slice-concat
// decompose)
pub mod convert_to_spatial_op;
// PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 6): the Divide -> Multiply pair
// (pipelines.cpp:474 — the builder's FIRST member: the const inverse,
// the FQ-backed re-FQ, the DQ-backed rescaled-quant chain, the
// non-const Divide(1, x) form)
pub mod convert_divide_to_multiply;
// GQA2 RECONCILE: member 89 — the si64->si32 boundary pass (new module,
// the shared convert_op_types machinery in convert_precision_to_fp)
pub mod convert_const_dynamic_dequantize_to_dequantize;
pub mod convert_depth2space;
pub mod convert_dq_raw_data_type_to_quantized;
pub mod convert_dynamic_dequantize_to_fakequantize;
pub mod convert_precision_to_i32;
pub mod dequantize_const;
// MILE-9 DSIE: the Dequantize absorption pair — the ui4 palletization
// LUT (:70) + the MixedFloatInQuantWeights mixed-precision arm (:72)
pub mod convert_scaleshift_to_depthwise;
pub mod convert_scatter;
pub mod convert_space2depth;
pub mod convert_to_mixed_precision;
pub mod convert_to_palletization_lut;
pub mod convert_transposedconv_to_conv;
pub mod convert_weights_to_i8;
// MILE-9 DSIE: the Deq propagation ENABLER (:53 — moves the Dequantize
// below the weight-side AffineReshape so the absorption can match)
pub mod propagate_and_fuse_quantize_dequantize;
// MILE-9 DSIE: the late tail — the view-like chain bypass
pub mod remove_view_like_ops_chain;
pub mod uniquify_branches;
pub mod uniquify_similar_ops;
// GQA2 RECONCILE: member 139 — the SDPA scale Multiply folds into the
// qk conv's static_scale (new module)
pub mod convert_reduce_to_pooling;
pub mod convert_reorder_to_permute_quantize;
pub mod convert_shape_to_4d;
pub mod convert_to_mem_permute;
pub mod convert_to_scale_shift;
pub mod convert_upsampling_to_strided_concat;
pub mod decompose_attention;
pub mod drivers;
pub mod expand_activation_channels;
pub mod fuse_activation_ops;
pub mod fuse_attention;
// MILE-3 DSIE2: member 22 — the RMS quartet fusion (the IE-exit
// census's IE.RMS 57; unblocks member 89 by removing the ReduceMeans)
pub mod fuse_rms_norm;
pub mod fuse_rope;
pub mod fuse_scale;
pub mod handle_large_kernels;
// GQA2 RECONCILE: member 145 — the axis-2 KV-cache scatters rewrite to
// the axis-0 form (new module)
pub mod group_query_attention_decomposition;
pub mod ie;
pub mod initial_low_precision_transformations;
pub mod insert_reorder_before_concat;
pub mod legalize_dilated_conv;
pub mod legalize_nd_mempermute;
pub mod mem_permute_processing;
pub mod merge_parallel_fully_connected;
pub mod move_permute_post_eltwise;
pub mod optimize_op_slice;
pub mod optimize_reduce_ops_with_mem_permute;
pub mod optimize_reorders;
pub mod optimize_slice_expand;
pub mod process_asymmetric_zero_points_for_matmul;
pub mod propagate_affine_reshape;
pub mod propagate_mem_permute_before_op;
pub mod propagate_mem_permute_through_eltwise;
pub mod propagate_mem_permute_through_softmax;
pub mod propagate_transpose;
pub mod resolve_scatter_update_by_transpose;
pub mod resolve_strided_slice;
pub mod shrink_matmul_groups;
pub mod split_fake_quant;
pub mod swap_convert_with_reshape_kind_ops;
pub mod swap_convert_with_sw_op;
pub mod swap_operations;
pub mod swap_operations_with_gather_and_slice;
pub mod swap_view_op_and_clamp;
pub mod transpose_to_permute_cast;
// LFM ROUND-16: the mask-window marshalling root's own member (IE 205
// — the SliceUpstreamWithAffineReshape firing on the [69] restore
// chain; round 15's BT-42 stop's owner)
pub mod unroll_fully_connected;
pub mod unroll_group_quantize;
pub mod upstream_slice;
// MNIST2 RECONCILE: the net-user-type boundary restoration (IE member
// 90 — the mnist input/output Convert pair's owner)
pub mod use_user_precision;

/// The per-pass error type (vpux/utils/core/error.hpp VPUX_THROW).
#[derive(Debug)]
pub struct PassError {
    pub pass: &'static str,
    pub message: String,
}

impl std::fmt::Display for PassError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "pass {} failed: {}", self.pass, self.message)
    }
}

impl std::error::Error for PassError {}

/// The shared pass context: compilation options (options_mapper.cpp /
/// compilation_options.cpp), the platform, and the analysis cache the
/// reference passes read through MLIR's analysis manager. Populated per
/// wave as the translated passes need it.
#[derive(Default)]
pub struct PassContext {
    /// config::Platform — NPU4000 for the first target arch.
    pub platform: Option<&'static str>,
    /// The blob-identifying options that MUST match the golden harness
    /// invocation (device_id, tiles, options string).
    pub compile_options: Vec<(String, String)>,
}

/// mlir::OperationPass<mlir::ModuleOp> shape — one pass over one nesting
/// level. The reference's ~300 passes each become one implementor.
pub trait Pass {
    /// The MLIR pass statistic name (e.g. "IE.seops-to-matmul").
    fn name(&self) -> &'static str;
    /// The pass's own citation: the reference .cpp file + line range of
    /// its runOnOperation (e.g. "dialect/IE/transforms/seops_to_matmul.cpp:30-84").
    fn reference(&self) -> &'static str;
    fn run(&mut self, module: &mut IrContext, ctx: &PassContext) -> Result<(), PassError>;
}

/// A pass that exists only as a registry entry until its wave lands —
/// running the pipeline over it is an honest "not yet translated" error,
/// never a silent no-op (the no-stand-in rule).
pub struct UntranslatedPass {
    pub id: &'static str,
    pub citation: &'static str,
    pub wave: u32,
}

impl Pass for UntranslatedPass {
    fn name(&self) -> &'static str {
        self.id
    }
    fn reference(&self) -> &'static str {
        self.citation
    }
    fn run(&mut self, _m: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        Err(PassError {
            pass: self.id,
            message: format!(
                "wave-{} pass not yet translated (reference: {})",
                self.wave, self.citation
            ),
        })
    }
}

/// mlir::OpPassManager — an ordered pass list over one nesting level.
pub struct OpPassManager {
    pub target: OpName,
    pub passes: Vec<Box<dyn Pass>>,
}

impl Default for OpPassManager {
    fn default() -> Self {
        OpPassManager {
            target: OpName::new("builtin", "module"),
            passes: Vec::new(),
        }
    }
}

impl OpPassManager {
    pub fn new(target: OpName) -> OpPassManager {
        OpPassManager {
            target,
            passes: Vec::new(),
        }
    }

    /// mlir::PassManager::addPass.
    pub fn add_pass(&mut self, p: Box<dyn Pass>) {
        self.passes.push(p);
    }

    pub fn run(&mut self, module: &mut IrContext, ctx: &PassContext) -> Result<(), PassError> {
        for p in self.passes.iter_mut() {
            p.run(module, ctx)?;
        }
        Ok(())
    }
}

/// The phase names of the reference DefaultHW pipeline, in order
/// (pipeline_strategies.cpp:45-56). The wave-N translation fills each
/// phase with the reference's actual pass sequence read from the
/// per-dialect `build*Pipeline` implementations
/// (src/NPU40XX/dialect_pipeline_strategy.cpp +
/// src/NPU40XX/pipelines_register.cpp + the per-dialect passes.cpp).
pub const DEFAULT_HW_PHASES: &[&str] = &[
    "initializePipeline",
    "buildDebatcherPipeline",
    "buildIEPipeline",
    "buildLowerIE2VPUPipeline",
    "buildVPUPipeline",
    "buildLowerVPU2VPUIPPipeline",
    "buildVPUIPPipeline",
];

/// The NPU40XX default-hw-mode pipeline skeleton: the phases in the
/// reference order, each holding (initially) only the phase boundary.
/// `zeolite vpux-pipeline` prints it; the golden gate is the byte-diff,
/// so the skeleton exists to be FILLED, never reordered.
pub fn npu40xx_default_hw_pipeline() -> OpPassManager {
    let mut pm = OpPassManager::new(OpName::new("builtin", "module"));
    // Phase boundaries are recorded as untranslated passes so an accidental
    // run fails loudly at the first unimplemented phase.
    for (i, phase) in DEFAULT_HW_PHASES.iter().enumerate() {
        pm.add_pass(Box::new(UntranslatedPass {
            id: *phase,
            citation: "pipelines/pipeline_strategies.cpp:45-56",
            wave: 3 + (i as u32 / 2),
        }));
    }
    pm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_hw_phases_in_reference_order() {
        assert_eq!(
            DEFAULT_HW_PHASES,
            &[
                "initializePipeline",
                "buildDebatcherPipeline",
                "buildIEPipeline",
                "buildLowerIE2VPUPipeline",
                "buildVPUPipeline",
                "buildLowerVPU2VPUIPPipeline",
                "buildVPUIPPipeline",
            ]
        );
        // Running the skeleton fails LOUDLY at the first phase (no silent
        // no-ops).
        let mut pm = npu40xx_default_hw_pipeline();
        let err = pm
            .run(&mut IrContext::default(), &PassContext::default())
            .unwrap_err();
        assert_eq!(err.pass, "initializePipeline");
    }
}
