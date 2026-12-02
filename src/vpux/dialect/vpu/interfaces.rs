//! GENERATED FILE — scripts/vpux-gen-vpu-ops.py (stage39-opsvpu) from
//! the pinned npu_compiler tree (0ce4ad625). DO NOT EDIT BY HAND; rerun
//! the generator. The discovery replicates scripts/vpux-census-supply.py
//! census_ops() exactly, so this table and the supply census count the
//! same 20 defs.
//!
//! These are DEFINITIONS — the dialect vocabulary (mlir-tblgen's
//! generated Op classes), each with its .td def citation and the
//! semantic .cpp the transcription is checked against. Pass BEHAVIOR is
//! separate and recorded, not faked: an entry here makes the name
//! resolvable (`DialectRegistry::lookup`), it does not claim the op's
//! verifiers/builders/conversion patterns are translated.

/// The VPU dialect's OpInterfaces (ops_interfaces.td) — the
/// DISPATCH SURFACE the pass families key on. Each entry cites
/// the .td def and carries the interface's method names; the
/// semantic implementations live in dialect/VPU/IR/
/// ops_interfaces.cpp. Behavior is a separate, recorded
/// deliverable: this is the vocabulary + the inventory.
///
/// NCEOpInterface attachment is NOT tablegen: the NCE.* ops pick
/// it up at RUNTIME from arch-specific external models
/// (NPU37XX/dialect/VPU/impl/nce_op_interfaces.cpp:101-116 — the
/// NCE40XX initializer reuses it through StrategiesInitializer;
/// the .td trait lists carry Sparse/Clustered/Tiling/VF instead).
pub struct VpuOpInterface {
    pub name: &'static str,
    pub td: &'static str,
    pub cpp: &'static str,
    pub description: &'static str,
    pub methods: &'static [&'static str],
}

/// The greppable registration form (census modeled-op scanner).
macro_rules! vpu_op_interface {
    ($dialect:literal, $name:literal, $td:literal, $cpp:literal,
     $description:literal, $methods:expr) => {
        VpuOpInterface {
            name: $name,
            td: $td,
            cpp: $cpp,
            description: $description,
            methods: $methods,
        }
    };
}

/// The FULL VPU OpInterface inventory (ops_interfaces.td) in file order.
pub fn vpu_op_interfaces() -> Vec<VpuOpInterface> {
    vec![
        vpu_op_interface!("VPU", "LayerOpInterface", "VPU/ops_interfaces.td:16 def VPU_LayerOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Base interface for VPU Layer Operation",
            &["getInputs", "getOutputs"]),
        vpu_op_interface!("VPU", "ClusteredOpInterface", "VPU/ops_interfaces.td:50 def VPU_ClusteredOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for clustered operations",
            &["checkStrategyCompatibility", "doesLayerChangeOutputAlignmentFitIntoCMX", "doesLayerFitIntoCMX", "getDistributedTypeForOpOperand", "getDistributedTypeForOpResult", "getExplicitDistributionInfoAttr", "getMultiClusterStrategy", "getOptimalNumClusters", "isOperationSplitOverBatchCompatible", "isOperationSplitOverGroupCompatible", "isOperationSplitOverHeightCompatible", "isOperationSplitOverKernelCompatible", "isOperationSplitOverWidthCompatible", "setMultiClusterStrategy"]),
        vpu_op_interface!("VPU", "SWOpInterface", "VPU/ops_interfaces.td:188 def VPU_SWOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for SW operations",
            &["fitIntoCMX", "supportCycleCostCalculation", "supportLoweringAsDMA"]),
        vpu_op_interface!("VPU", "SwIoDmaOpInterface", "VPU/ops_interfaces.td:215 def VPU_SwIoDmaOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for SW operations using DMA exclusively to access IOs",
            &["getDuplicatedNumClusters", "getDuplicatedNumShaves"]),
        vpu_op_interface!("VPU", "AuxiliaryBufferOpInterface", "VPU/ops_interfaces.td:242 def VPU_AuxiliaryBufferOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for SHAVE operations that can work with an auxiliary input buffer",
            &["getAuxiliaryBuffers"]),
        vpu_op_interface!("VPU", "SparseOpInterface", "VPU/ops_interfaces.td:259 def VPU_SparseOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for sparse operations",
            &["sparsitySupport"]),
        vpu_op_interface!("VPU", "NCEOpInterface", "VPU/ops_interfaces.td:276 def VPU_NCEOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Base interface for VPU NCE Operations",
            &["addWorkload", "getKernelSizeVal", "getMpeEngine", "getMpeMode", "getODUScaling", "getPPE", "getPad", "getReduceTensorMinMax", "getReduceXyMax", "getReduceXyMin", "getStridesVal", "getWeightTableBiasOperand", "getWeightTableDataPtrOperand", "getWeightTableScaleOperand", "getWeightTableSpPtrOperand", "getWeightZeroPointsOperand", "getWeightsOperand", "getWeightsTableOperand", "getWorkloads", "hasReduceOutput", "setPPE", "verifyInputType"]),
        vpu_op_interface!("VPU", "ShapeInfoOpInterface", "VPU/ops_interfaces.td:475 def VPU_ShapeInfoOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for operations that require 4D shapes after shape legalization",
            &["verifyShapeInfo"]),
        vpu_op_interface!("VPU", "TilingBuilderOpInterface", "VPU/ops_interfaces.td:496 def VPU_TilingBuilderOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for operations to reify the provided tiling configuration",
            &["adjustAttrs", "backInferTileInfo", "fwdInferOutputTile", "getMainOutputTile", "getMaxNumTiles", "getOutputTiling", "getTilingStrategy"]),
        vpu_op_interface!("VPU", "TilingViewLikeOpInterface", "VPU/ops_interfaces.td:572 def VPU_TilingViewLikeOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for view like operations to calculate tiling configuration",
            &["adjustAttrs", "backInferTileInfo", "backInferTilingDim", "backInferTilingStrategy", "inferTilingDim", "inferTilingStrategy", "isSupportedOutTile", "isSupportedTilingDim", "isSupportedTilingDimWithRestrictions", "isVFSupported"]),
        vpu_op_interface!("VPU", "VerticalFusionOpInterface", "VPU/ops_interfaces.td:677 def VPU_VerticalFusionOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for operations which might be vertically fused",
            &["isVFSupported", "restrictedFusionAxes"]),
        vpu_op_interface!("VPU", "TilingInfoOpInterface", "VPU/ops_interfaces.td:707 def VPU_TilingInfoOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for operations to provide information about required/supported tiling configurations",
            &["isPipeliningTilingSupported", "isPrefetchingTilingSupported", "isSupportedTiling", "isSupportedTilingStrategy", "requiresAllBuffersInCMX"]),
        vpu_op_interface!("VPU", "EltwiseOp", "VPU/ops_interfaces.td:764 def VPU_EltwiseOp", "dialect/VPU/IR/ops_interfaces.cpp",
            "",
            &[]),
        vpu_op_interface!("VPU", "ViewLikeOpInterface", "VPU/ops_interfaces.td:772 def VPU_ViewLikeOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for VPU view-like ops",
            &[]),
        vpu_op_interface!("VPU", "DistributedCastOpInterface", "VPU/ops_interfaces.td:782 def VPU_DistributedCastOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for VPU cast ops which could propagate distributed type",
            &["inferCastedTypeAndDistribution"]),
        vpu_op_interface!("VPU", "GroupedViewLikeOpInterface", "VPU/ops_interfaces.td:800 def VPU_GroupedViewLikeOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for grouped VPU view-like ops",
            &[]),
        vpu_op_interface!("VPU", "DDRAccessOpInterface", "VPU/ops_interfaces.td:810 def VPU_DDRAccessOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for VPU DDR access ops, this only applies to SW layers right now",
            &["isDDRAccessNecessaryOrBeneficial"]),
        vpu_op_interface!("VPU", "AlignedWorkloadChannelsOpInterface", "VPU/ops_interfaces.td:827 def VPU_AlignedWorkloadChannelsOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for operations to provide information about channels supported for workload",
            &["getSupportedWorkLoadChannels"]),
        vpu_op_interface!("VPU", "ClusterBroadcastingOpInterface", "VPU/ops_interfaces.td:858 def VPU_ClusterBroadcastingOpInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "Interface for layers to check if it is broadcast capable",
            &["isBroadcastCapable"]),
        vpu_op_interface!("VPU", "BoundsRepresentationInterface", "VPU/ops_interfaces.td:874 def VPU_BoundsRepresentationInterface", "dialect/VPU/IR/ops_interfaces.cpp",
            "",
            &["getBoundsRepresentation", "setBoundsRepresentation"]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vpu_interface_count_matches_census_supply() {
        // the committed supply census: 20 VPU rows from
        // ops_interfaces.td
        assert_eq!(vpu_op_interfaces().len(), 20);
    }

    #[test]
    fn the_dispatch_surface_families() {
        let names: Vec<&str> = vpu_op_interfaces().into_iter().map(|i| i.name).collect();
        // the pass-family keys: NCE, sparsity, view-like, eltwise,
        // VerticalFusion, tiling, clustering
        for expected in [
            "NCEOpInterface",
            "SparseOpInterface",
            "ViewLikeOpInterface",
            "EltwiseOp",
            "VerticalFusionOpInterface",
            "TilingBuilderOpInterface",
            "ClusteredOpInterface",
            "SWOpInterface",
            "LayerOpInterface",
            "DDRAccessOpInterface",
        ] {
            assert!(names.contains(&expected), "missing {expected}");
        }
    }

    #[test]
    fn nce_interface_methods() {
        // ops_interfaces.td:276 VPU_NCEOpInterface — the kernel/
        // stride/pad/PPE accessors the NCE passes dispatch on
        let nce = vpu_op_interfaces()
            .into_iter()
            .find(|i| i.name == "NCEOpInterface")
            .unwrap();
        for m in ["getKernelSizeVal", "getStridesVal", "getPad", "getPPE"] {
            assert!(nce.methods.contains(&m), "missing {m}");
        }
        assert!(nce.td.contains("ops_interfaces.td:276"));
    }
}
