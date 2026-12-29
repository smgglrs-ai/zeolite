//! CycleCostInfo — 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/core/cycle_cost_info.cpp` (87 l).
//!
//! The per-op cycle costs come from the VPUNN cost model
//! (`vpu_cost_model.h`, a PREBUILT closed library — libvpu_cost_model —
//! linked by the reference, not source in the npu_compiler tree). The
//! translation therefore stands at the same boundary the reference does:
//! cost values are INPUTS supplied by a query function
//! (`CycleCostInterface::getOperationCycleCost`), and this module owns the
//! caching + invalid-cost discipline around them.

use std::collections::HashMap;

use crate::vpux::ir::{IrContext, OpId};

/// VPU cost-model constants
/// (dialect/VPU/utils/cost_model/cost_model.hpp:95-97; MAX_VAL = u32::MAX).
pub const NO_COST: u64 = 0;
pub const UNIT_COST: u64 = 1;
pub const INVALID_COST_BASE: u64 = (u32::MAX as u64) - 100;

/// cycle_cost_info.hpp: CycleCostInfo.
pub struct CycleCostInfo {
    /// _cycleCosts — cache keyed by op.
    cycle_costs: HashMap<OpId, u64>,
    /// _numOfTasksWithInvalidCost.
    num_of_tasks_with_invalid_cost: usize,
    /// _layersWithInvalidCost — op-name strings (+kernel name for
    /// SwKernelOp).
    layers_with_invalid_cost: std::collections::BTreeSet<String>,
    /// The arch (config::getArch) — recorded, used by the cost query.
    pub arch_kind: Option<&'static str>,
}

impl CycleCostInfo {
    /// cycle_cost_info.cpp:15-27 — the ctor caches nothing eagerly; costs
    /// are queried lazily through getCycleCost.
    pub fn new(arch_kind: Option<&'static str>) -> CycleCostInfo {
        CycleCostInfo {
            cycle_costs: HashMap::new(),
            num_of_tasks_with_invalid_cost: 0,
            layers_with_invalid_cost: std::collections::BTreeSet::new(),
            arch_kind,
        }
    }

    /// cycle_cost_info.cpp:29-47 updateAndStoreInvalidCostCycles — costs
    /// >= INVALID_COST_BASE (or NO_COST) are counted, attributed to the
    /// > layer, and replaced by UNIT_COST.
    pub fn update_and_store_invalid_cost_cycles(
        &mut self,
        cycle_cost: &mut u64,
        ctx: &IrContext,
        op: OpId,
    ) {
        if *cycle_cost < INVALID_COST_BASE && *cycle_cost != NO_COST {
            return;
        }

        if *cycle_cost >= INVALID_COST_BASE {
            let mut layer_type_str = ctx.op(op).name.to_string();
            // store kernel name for SwKernel ops (:37-39)
            if ctx.op(op).name.dialect == "VPUIP" && ctx.op(op).name.op == "SwKernel" {
                if let Some(kernel) = ctx.get_attr(op, "kernel_function") {
                    if let Some(k) = kernel.as_str() {
                        layer_type_str = format!("{}.{}", layer_type_str, k);
                    }
                }
            }
            self.num_of_tasks_with_invalid_cost += 1;
            self.layers_with_invalid_cost.insert(layer_type_str);
        }
        *cycle_cost = UNIT_COST;
    }

    /// cycle_cost_info.cpp:49-57 storeCycleCost.
    pub fn store_cycle_cost(&mut self, mut cycle_cost: u64, ctx: &IrContext, op: OpId) {
        // Sanity check (:51-53) — an overwrite is traced, not an error
        if self.cycle_costs.contains_key(&op) {
            // trace only in the reference
        }
        self.update_and_store_invalid_cost_cycles(&mut cycle_cost, ctx, op);
        self.cycle_costs.insert(op, cycle_cost);
    }

    /// cycle_cost_info.cpp:59-78 getCycleCost — cache-first; the query
    /// function stands in for costInterface.getOperationCycleCost
    /// (VPUIP::CycleCostInterface — the per-op implementation lives with
    /// the VPUIP dialect ops, wave 6; ops WITHOUT the interface return
    /// NO_COST, exactly like the failed dyn_cast at :64-66).
    pub fn get_cycle_cost<F: FnOnce(OpId) -> Option<u64>>(
        &mut self,
        ctx: &IrContext,
        op: Option<OpId>,
        query: F,
    ) -> u64 {
        let op = match op {
            None => return NO_COST, // :61-63
            Some(o) => o,
        };

        // ops not carrying the CycleCostInterface -> NO_COST (:64-67).
        // The interface predicate: only VPUIP layer ops implement it; the
        // corpus of interface ops grows with the dialect waves.
        if !implements_cycle_cost_interface(ctx, op) {
            return NO_COST;
        }

        if let Some(&cost) = self.cycle_costs.get(&op) {
            return cost;
        }

        let cycle_cost = query(op).unwrap_or(NO_COST);
        self.store_cycle_cost(cycle_cost, ctx, op);
        self.cycle_costs[&op]
    }

    pub fn num_of_tasks_with_invalid_cost(&self) -> usize {
        self.num_of_tasks_with_invalid_cost
    }

    pub fn layers_with_invalid_cost(&self) -> &std::collections::BTreeSet<String> {
        &self.layers_with_invalid_cost
    }
}

/// The CycleCostInterface predicate (VPUIP ops implementing
/// CycleCostInterface — cycle_cost_info.cpp:64 dyn_cast). The concrete
/// trait-op list is defined by the VPUIP .td interfaces; the layer ops
/// carrying cycle costs are the task-level ops.
fn implements_cycle_cost_interface(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "VPUIP"
        && matches!(
            n.op.as_str(),
            "NCEClusterTask" | "SwKernel" | "NNDMA" | "Copy" | "DPUTask" | "PPETask"
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{IrContext, OpBuilder, OpName};

    fn f16(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    #[test]
    fn caching_and_invalid_costs() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (nce, ie) = {
            let mut b = OpBuilder::new(&mut ctx);
            let nce = b.create(OpName::new("VPUIP", "NCEClusterTask"), vec![], vec![], mb);
            let ie = b.create(OpName::new("IE", "Add"), vec![], vec![f16(4)], mb);
            (nce, ie)
        };
        let mut cci = CycleCostInfo::new(Some("NPU40XX"));

        // IE op has no CycleCostInterface -> NO_COST without querying
        assert_eq!(
            cci.get_cycle_cost(&ctx, Some(ie), |_| unreachable!()),
            NO_COST
        );

        // a real cost is cached and returned identically
        assert_eq!(cci.get_cycle_cost(&ctx, Some(nce), |_| Some(1234)), 1234);
        assert_eq!(
            cci.get_cycle_cost(&ctx, Some(nce), |_| unreachable!()),
            1234
        );

        // invalid costs (>= INVALID_COST_BASE) become UNIT_COST and are
        // attributed (cycle_cost_info.cpp:29-47)
        let mut bad = INVALID_COST_BASE + 5;
        cci.update_and_store_invalid_cost_cycles(&mut bad, &ctx, nce);
        assert_eq!(bad, UNIT_COST);
        assert_eq!(cci.num_of_tasks_with_invalid_cost(), 1);
        assert!(cci
            .layers_with_invalid_cost()
            .contains("VPUIP.NCEClusterTask"));

        // NO_COST also maps to UNIT_COST (the `!= NO_COST` early-out)
        let mut zero = NO_COST;
        cci.update_and_store_invalid_cost_cycles(&mut zero, &ctx, nce);
        assert_eq!(zero, UNIT_COST);

        // None op -> NO_COST (:61-63)
        assert_eq!(cci.get_cycle_cost(&ctx, None, |_| unreachable!()), NO_COST);
    }

    #[test]
    fn sw_kernel_layer_name() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let sw = {
            let mut b = OpBuilder::new(&mut ctx);
            let sw = b.create(OpName::new("VPUIP", "SwKernel"), vec![], vec![], mb);
            b.ctx().set_attr(
                sw,
                "kernel_function",
                crate::vpux::ir::Attribute::Str("gemm_bf16".into()),
            );
            sw
        };
        let mut cci = CycleCostInfo::new(None);
        let mut bad = INVALID_COST_BASE;
        cci.update_and_store_invalid_cost_cycles(&mut bad, &ctx, sw);
        assert!(cci
            .layers_with_invalid_cost()
            .contains("VPUIP.SwKernel.gemm_bf16"));
    }
}
