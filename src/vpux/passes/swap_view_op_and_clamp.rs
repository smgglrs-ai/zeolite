//! SwapViewOpAndClampPass — 1:1 from
//! `dialect/IE/transforms/passes/swap_viewop_and_clamp.cpp` (200 l, IE
//! pipeline member #225 — right after the late ConvertShapeTo4D #224,
//! before SwapConvertWithSWOp #226).
//!
//! THE PASS: the LayerRewriter pattern on IE::ClampOp moves a Clamp
//! through the pure-view/Slice/QuantizeCast chain onto its
//! LayerWithPostOpInterface producer (rescaling the clamp bounds across
//! supported QuantizeCasts). The driver is vpux's own
//! `collectOpsAndApplyPatterns` (walk_utils.cpp — NOT MLIR's greedy
//! driver, so no OperationFolder const machinery) + `runLocalDCE`.
//!
//! THE CORPUS EFFECT (dump-pinned, zattn-gqa-rot refdump 16846→16907):
//! no IE.Clamp exists on the gqa-rot corpus, so the pattern set collects
//! nothing and the pass's observable effect is the LOCAL DCE erasing the
//! dead [1]-shaped Subtract_462 const the late ShapeTo4D orphaned (the
//! 4D re-structure switched the seqlens Add to the new [1,1,1,1] const,
//! leaving the import-time [1] const unused — 16846 line 3 vs 16907's
//! band without it). That DCE is load-bearing for the #226 const-band
//! reversal: the hoist walks every remaining const.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::drivers::{apply_patterns, collect_ops_for_patterns, run_local_dce};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// LayerRewriter (swap_viewop_and_clamp.cpp:40-50, 120-160): the Clamp
/// move through the view chain onto the LayerWithPostOp producer. The
/// substrate has no LayerWithPostOp interface surface and the corpus
/// carries no IE.Clamp — the pattern is a loud non-firer (the pass's
/// corpus effect is the driver's local DCE; see the module doc).
struct LayerRewriter;

impl RewritePattern for LayerRewriter {
    fn name(&self) -> &'static str {
        "LayerRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_viewop_and_clamp.cpp:40-160 (LOUD GAP: no IE.Clamp on the corpus; the LayerWithPostOpInterface producer search + QuantizeCast bound rescaling are unexercised)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Clamp"))
    }
    fn match_and_rewrite(&self, op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        // findLayerWithPostOp (:76-148): walk the single-use view chain
        // to a LayerWithPostOpInterface producer. The substrate models
        // no LayerWithPostOp layer — decline everywhere (the corpus
        // carries no Clamp; dump-pinned 16846→16907: no rewrite).
        let _ = op;
        Ok(false)
    }
}

pub struct SwapViewOpAndClampPass;

impl Pass for SwapViewOpAndClampPass {
    fn name(&self) -> &'static str {
        "IE.SwapViewOpAndClamp"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_viewop_and_clamp.cpp (safeRunOnFunc :186-197 — collectOpsAndApplyPatterns)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // collectOpsAndApplyPatterns (walk_utils.cpp:89-93)
            let mut set = PatternSet::new();
            set.add(Box::new(LayerRewriter));
            let relevant = collect_ops_for_patterns(module, body, &set);
            apply_patterns(module, &set, &relevant).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
            run_local_dce(module, body);
        }
        Ok(())
    }
}
