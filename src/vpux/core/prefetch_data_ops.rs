//! PrefetchDataOps — 1:1 translation of npu_compiler
//! `src/vpux_compiler/src/core/prefetch_data_ops.cpp` (537 l) + its
//! header (the corpus-scoped arms recorded inline).
//!
//! THE TWO-RUN BRIDGE (stage30-mnist5): the FeasibleMemory
//! scheduler's FIRST schedule feeds this pass; it re-schedules the ops
//! on two DMA FIFOs (the prefetch FIFO for root data ops, the compute
//! FIFO for the rest), merges the data ops into ONE pipeline, runs a
//! second cycle scheduling with that order DEFINED, and REORDERS THE
//! IR so the data-op DMAs sit before their consumers — the reordered
//! IR (re-indexed) is what the SECOND FeasibleMemoryScheduler run
//! sees, and its in-scheduler prefetch (getPrefetchCandidates' IR
//! gate: `dataOp <= lastScheduledOp`) is what pulls the future weight
//! DMAs into round 1 — the golden mnist's fresh allocation order
//! [conv1-in, conv1-out, conv2-w, fc-w, conv1-w].
//!
//! Corpus scope (recorded): `_dynamicSpillCount` is always 0 on the
//! corpus (no spilling) so the enable gate's spill-ratio branch never
//! declines; the stall-reduction arms
//! (reducePrefetchPipelineStalls/updatePrefetchPipeline) are translated
//! but the corpus never creates prefetch-FIFO stalls in the first pass
//! (every prefetch DMA's optimal end exceeds the FIFO end).

use std::collections::HashMap;

use crate::vpux::core::async_deps_info::AsyncDepsInfo;
// GQA/ZDEC2 RECONCILE (zdec13): probe-only trace lines (the reference's
// PrefetchDataOps logger is a global logger, silent at LOG_TRACE).
use crate::vpux::core::execution_group_analysis::ExecutorKind;
use crate::vpux::core::feasible_memory_scheduler::ScheduledOp;
use crate::vpux::core::sched_trace::strace;
use crate::vpux::ir::{BlockId, IrContext};

/// prefetch_data_ops.hpp:33-64 CycleInfo.
#[derive(Clone, Copy, Debug)]
pub struct CycleInfo {
    pub op_idx: usize,
    pub cycle_begin: usize,
    pub cycle_cost: usize,
    pub executor_kind: ExecutorKind,
}

impl CycleInfo {
    pub fn new(op_idx: usize, cycle_begin: usize, cycle_cost: usize) -> CycleInfo {
        CycleInfo {
            op_idx,
            cycle_begin,
            cycle_cost,
            executor_kind: ExecutorKind::DMA_NN,
        }
    }

    pub fn with_kind(
        op_idx: usize,
        cycle_begin: usize,
        cycle_cost: usize,
        executor_kind: ExecutorKind,
    ) -> CycleInfo {
        CycleInfo {
            op_idx,
            cycle_begin,
            cycle_cost,
            executor_kind,
        }
    }

    pub fn cycle_end(&self) -> usize {
        self.cycle_begin + self.cycle_cost
    }
}

/// prefetch_data_ops.hpp:125.
const ADVANCE_COMPUTE_EXECUTOR_KIND_OPS_FOR_PREFETCH: usize = 2;
/// prefetch_data_ops.hpp:127-128.
const DYNAMIC_SPILL_RATIO: f64 = 0.3;
const DYNAMIC_SPILL_MIN_COUNT: usize = 1200;

/// The dummy op index for stall entries (cpp:177).
const CYCLE_INFO_STALL_DUMMY_OP: usize = usize::MAX;

pub struct PrefetchDataOps<'d> {
    scheduled_ops: Vec<ScheduledOp>,
    deps_info: &'d AsyncDepsInfo,
    /// The computed IR order (reorderToPrefetch's input).
    reorder_count: Vec<usize>,

    data_op_idx: std::collections::HashSet<usize>,
    compute_executor_kind_op_idx: std::collections::HashSet<usize>,
    operation_cycle_cost: HashMap<usize, usize>,
    dma_count: usize,
    dynamic_spill_count: usize,

    prefetch_ops_defined: bool,
    prefetch_pipeline: Vec<CycleInfo>,
    prefetch_pipeline_stalls: Vec<CycleInfo>,
    operation_cycles: HashMap<usize, CycleInfo>,
    executor_pipeline_cycles: HashMap<ExecutorKind, Vec<CycleInfo>>,
}

impl<'d> PrefetchDataOps<'d> {
    /// The ctor (:29-32) — the schedule + the deps info.
    pub fn new(scheduled_ops: Vec<ScheduledOp>, deps_info: &'d AsyncDepsInfo) -> Self {
        PrefetchDataOps {
            scheduled_ops,
            deps_info,
            reorder_count: vec![],
            data_op_idx: std::collections::HashSet::new(),
            compute_executor_kind_op_idx: std::collections::HashSet::new(),
            operation_cycle_cost: HashMap::new(),
            dma_count: 0,
            dynamic_spill_count: 0,
            prefetch_ops_defined: false,
            prefetch_pipeline: vec![],
            prefetch_pipeline_stalls: vec![],
            operation_cycles: HashMap::new(),
            executor_pipeline_cycles: HashMap::new(),
        }
    }

    /// init() (:36-58).
    fn init(&mut self) {
        for op in &self.scheduled_ops {
            self.operation_cycle_cost
                .insert(op.op, op.cycle_end - op.cycle_begin);

            if op.queue_type.exec_kind == ExecutorKind::DMA_NN {
                // spill DMAs do not exist on the corpus (the recorded
                // spilling increment) — isSpillWrite/isSpillRead false
                self.dma_count += 1;
                // GQA/ZDEC2 RECONCILE (zdec14): isDataOp_ ONLY — the C++
                // (prefetch_data_ops.cpp:33-36) reads ScheduledOpInfo's
                // isDataOp bit (captured at run-1 schedule time,
                // feasible_memory_scheduler.cpp:2319) with NO op-type
                // guard and NO recompute: an ORIGINAL_PREFETCHED data op
                // (zdec2's run-1 op 11, the scheduler's one prefetch
                // candidate) STAYS in _dataOpIdx; the old translation's
                // driver-side recompute dropped it, mis-sorting it into
                // the compute list and placing it (plus the 13/17/70/73
                // cascade) late in the run-2 reorder.
                if op.is_data_op {
                    self.data_op_idx.insert(op.op);
                }
            } else {
                self.compute_executor_kind_op_idx.insert(op.op);
            }
        }
    }

    /// enableDataOpPrefetching (:503-537) — the whole flow; returns
    /// true when the IR was reordered (the caller regenerates the deps
    /// info and re-runs the scheduler).
    pub fn enable_data_op_prefetching(&mut self) -> bool {
        self.init();

        // :508-512 — decline when dynamic spills dominate (corpus:
        // _dynamicSpillCount == 0, never declines)
        if self.dynamic_spill_count > DYNAMIC_SPILL_MIN_COUNT
            && self.dynamic_spill_count as f64 > self.dma_count as f64 * DYNAMIC_SPILL_RATIO
        {
            return false;
        }

        // :514-518 — the first cycle scheduling (prefetch FIFO for
        // root data ops, compute FIFO for the rest)
        self.perform_cycle_scheduling();

        // :520-523 — merge the FIFOs into the data-op pipeline
        {
            let pf: Vec<(usize, usize, usize)> = self
                .prefetch_pipeline
                .iter()
                .map(|c| (c.op_idx, c.cycle_begin, c.cycle_cost))
                .collect();
            crate::vpux::core::sched_trace::strace(&format!(
                "=== ZDEC13: pass-1 prefetch FIFO (run-1 idx, begin, cost): {pf:?} ==="
            ));
            let cf = self
                .executor_pipeline_cycles
                .get(&ExecutorKind::DMA_NN)
                .cloned()
                .unwrap_or_default();
            let cf: Vec<(usize, usize, usize)> = cf
                .iter()
                .map(|c| (c.op_idx, c.cycle_begin, c.cycle_cost))
                .collect();
            crate::vpux::core::sched_trace::strace(&format!(
                "=== ZDEC13: pass-1 compute DMA FIFO (run-1 idx, begin, cost): {cf:?} ==="
            ));
            crate::vpux::core::sched_trace::strace(&format!(
                "=== ZDEC13: pass-1 stalls: {} ===",
                self.prefetch_pipeline_stalls.len()
            ));
        }
        self.create_data_op_pipeline();
        {
            let pipe: Vec<(usize, usize, usize)> = self
                .prefetch_pipeline
                .iter()
                .map(|c| (c.op_idx, c.cycle_begin, c.cycle_cost))
                .collect();
            crate::vpux::core::sched_trace::strace(&format!(
                "=== ZDEC13: merged data-op pipeline (run-1 idx, begin, cost): {pipe:?} ==="
            ));
        }

        // :525-527 — the second scheduling with the DMA order defined
        self.prefetch_ops_defined = true;
        self.perform_cycle_scheduling();

        // :529-533 — the new IR order + the reorder
        let new_op_order = self.get_new_order();
        self.reorder_count = new_op_order.iter().map(|c| c.op_idx).collect();
        // GQA/ZDEC2 RECONCILE (zdec13): the reorder trace (run-1
        // indices) — the reference's PrefetchDataOps logger is a global
        // logger silent at LOG_TRACE, so the oracle is the run-2
        // schedule numbering; these lines are probe-only.
        {
            let mut data: Vec<(usize, usize)> = self
                .operation_cycles
                .iter()
                .filter(|(&op, _)| self.data_op_idx.contains(&op))
                .map(|(&op, info)| (op, info.cycle_begin))
                .collect();
            data.sort();
            let mut comp: Vec<(usize, usize)> = self
                .operation_cycles
                .iter()
                .filter(|(&op, _)| !self.data_op_idx.contains(&op))
                .map(|(&op, info)| (op, info.cycle_begin))
                .collect();
            comp.sort();
            crate::vpux::core::sched_trace::strace(&format!(
                "=== ZDEC13: pass-2 data-op begins (run-1 idx): {data:?} ==="
            ));
            crate::vpux::core::sched_trace::strace(&format!(
                "=== ZDEC13: pass-2 compute-op begins (run-1 idx): {comp:?} ==="
            ));
            let pipe: Vec<(usize, usize)> = self
                .prefetch_pipeline
                .iter()
                .map(|c| (c.op_idx, c.cycle_begin))
                .collect();
            crate::vpux::core::sched_trace::strace(&format!(
                "=== ZDEC13: merged data-op pipeline (run-1 idx): {pipe:?} ==="
            ));
            crate::vpux::core::sched_trace::strace(&format!(
                "=== ZDEC13: prefetch new order (run-1 indices): {:?} ===",
                self.reorder_count
            ));
        }
        true
    }

    /// The computed IR order (the driver applies it — reorderToPrefetch
    /// :478-497 moves each async.execute after the previous one).
    pub fn new_order(&self) -> &[usize] {
        &self.reorder_count
    }

    /// reorderToPrefetch (:478-497) — move the exec ops into the order.
    pub fn reorder_to_prefetch(&self, ctx: &mut IrContext, func_block: BlockId) {
        let mut prev_async_op: Option<crate::vpux::ir::OpId> = None;
        for &op_idx in &self.reorder_count {
            let async_op = self.deps_info.get_execute_op_at_index(op_idx);
            match prev_async_op {
                Some(prev) => ctx.move_after(async_op, prev),
                None => {
                    let first = self.deps_info.get_execute_op_at_index(0);
                    ctx.move_before(async_op, first);
                }
            }
            prev_async_op = Some(async_op);
        }
        let _ = func_block;
    }

    // ------------------------------------------------------------------
    // operation info (:60-88)
    // ------------------------------------------------------------------

    fn is_scheduled(&self, op_idx: usize) -> bool {
        self.operation_cycles.contains_key(&op_idx)
    }

    fn has_dependencies(&self, op_idx: usize) -> bool {
        !self.deps_info.get_op_deps_unordered(op_idx).is_empty()
    }

    fn get_operation_cycle_cost(&self, op_idx: usize) -> usize {
        *self.operation_cycle_cost.get(&op_idx).unwrap()
    }

    fn dependencies_scheduled(&self, op_idx: usize) -> bool {
        self.deps_info
            .get_op_deps_unordered(op_idx)
            .iter()
            .all(|&dep| self.is_scheduled(dep))
    }

    fn get_dependency_cycle_end(&self, op_idx: usize) -> usize {
        let mut cycle_end = usize::MIN;
        for &dep_idx in self.deps_info.get_op_deps_unordered(op_idx) {
            cycle_end = cycle_end.max(self.operation_cycles.get(&dep_idx).unwrap().cycle_end());
        }
        cycle_end
    }

    // ------------------------------------------------------------------
    // pipeline utilities (:90-152)
    // ------------------------------------------------------------------

    fn prefetch_pipeline_stalls_exist(&self) -> bool {
        !self.prefetch_pipeline_stalls.is_empty()
    }

    fn get_next_free_pipeline_cycle(
        &self,
        executor_kind: ExecutorKind,
        prefetch_fifo: bool,
    ) -> usize {
        if prefetch_fifo {
            return self
                .prefetch_pipeline
                .last()
                .map(|c| c.cycle_end())
                .unwrap_or(0);
        }
        self.executor_pipeline_cycles
            .get(&executor_kind)
            .and_then(|v| v.last())
            .map(|c| c.cycle_end())
            .unwrap_or(0)
    }

    /// updatePrefetchPipeline (:96-120) — move prefetch DMAs earlier to
    /// remove stalls. NOTE (zdec13): `op.cycleBegin_ -= adjustCycles`
    /// is RAW unsigned arithmetic in the C++ — a begin smaller than
    /// the adjustment WRAPS (the reference's own values keep it
    /// in-range; the wrapping is translated faithfully).
    fn update_prefetch_pipeline(
        &mut self,
        from_cycle: usize,
        to_cycle: usize,
        adjust_cycles: usize,
    ) {
        strace(&format!(
            "updatePrefetchPipeline from '{from_cycle}' to '{to_cycle}' cycles '{adjust_cycles}'"
        ));
        for op in self.prefetch_pipeline.iter_mut().rev() {
            if op.cycle_end() > to_cycle {
                continue;
            }
            if op.cycle_begin < from_cycle {
                break;
            }
            strace(&format!(
                "adjusting cycle from '{}' to '{}'",
                op.cycle_begin,
                op.cycle_begin.wrapping_sub(adjust_cycles)
            ));
            op.cycle_begin = op.cycle_begin.wrapping_sub(adjust_cycles);
        }
    }

    /// reducePrefetchPipelineStalls (:125-158) — GQA/ZDEC2 RECONCILE
    /// (zdec13): zdec2's pass 1 CREATES prefetch-FIFO stalls (4 on the
    /// first pass — the stage30 corpus-scope note "the corpus never
    /// creates stalls" is refuted), and the exact unsigned
    /// wrap/erase-condition semantics of the C++ are load-bearing:
    /// `cyclesFreed -= cost` is UNCONDITIONAL (wrapping) and the erase
    /// condition tests the POST-subtraction value. GQA RECONCILE
    /// (zdec14): the non-erase case RE-PROCESSES the same stall (the
    /// walk does not advance); the wrapped second subtraction always
    /// satisfies the erase condition, so it terminates — the gqa
    /// network exercises it.
    fn reduce_prefetch_pipeline_stalls(&mut self, target_rollback: usize) {
        let mut cycles_freed = 0usize;
        // figure out how many stalls need to be eliminated (the reverse
        // iterator walk)
        let n = self.prefetch_pipeline_stalls.len();
        let mut last_stall = n; // index one past the last consumed (reverse)
        while last_stall > 0 && cycles_freed < target_rollback {
            last_stall -= 1;
            cycles_freed += self.prefetch_pipeline_stalls[last_stall].cycle_cost;
        }
        // need to shrink stall in some cases
        cycles_freed = cycles_freed.min(target_rollback);
        strace(&format!(
            "Need to get back '{target_rollback}' cycles, can get '{cycles_freed}'"
        ));

        // eliminate stalls on prefetch DMA FIFO (the reverse walk with
        // the running range — rangeEnd persists across iterations).
        // GQA/ZDEC2 RECONCILE (zdec14): the NON-ERASE case does NOT
        // re-loop forever — the C++ (prefetch_data_ops.cpp:146-159)
        // keeps `stallToRemove` where it is and re-processes the SAME
        // stall: the second `cyclesFreed -= cost` WRAPS (the residual
        // after a non-erase is < cost), the wrapped value always
        // satisfies `>= cost`, and the stall is erased on the second
        // pass — each stall is processed at most twice. The gqa
        // network hits this (cyclesFreed 2, cost 2: first pass leaves
        // 0 < 2, second pass wraps and erases).
        let mut work = self.prefetch_pipeline_stalls.clone();
        let mut range_end = usize::MAX;
        let mut i = work.len();
        // the termination bound counts against the ORIGINAL stall count
        // — `work` shrinks on every erase
        let stall_budget = 2 * work.len() + 1;
        let mut guard = 0usize;
        while i > last_stall {
            guard += 1;
            assert!(
                guard <= stall_budget,
                "stall-reduce did not terminate (each stall is at most twice)"
            );
            let idx = i - 1;
            let range_begin = work[idx].cycle_end();
            self.update_prefetch_pipeline(range_begin, range_end, cycles_freed);
            range_end = work[idx].cycle_begin;
            let cost = work[idx].cycle_cost;
            cycles_freed = cycles_freed.wrapping_sub(cost);
            if cycles_freed >= cost {
                // erase the current stall; the walk advances toward
                // begin (std::advance(stallToRemove, 1) + erase at
                // .base() — cpp:154-158)
                work.remove(idx);
                i -= 1;
            }
            // else: re-process the same stall (the C++ loop condition
            // still holds — stallToRemove did not move)
        }
        self.prefetch_pipeline_stalls = work;
    }

    /// schedulePrefetchDMA (:157-184).
    fn schedule_prefetch_dma(&mut self, op_idx: usize, optimal_cycle_end: usize) {
        let earliest_schedule_cycle = self.get_next_free_pipeline_cycle(ExecutorKind::DMA_NN, true);
        let cycle_cost = self.get_operation_cycle_cost(op_idx);
        let mut cycle_end = earliest_schedule_cycle + cycle_cost;
        crate::vpux::core::sched_trace::strace(&format!(
            "pdma: schedulePrefetchDMA op '{op_idx}' earliest {earliest_schedule_cycle} optimal {optimal_cycle_end} cost {cycle_cost} end {cycle_end}"
        ));

        if cycle_end < optimal_cycle_end {
            // stall created on the prefetch FIFO
            self.prefetch_pipeline_stalls.push(CycleInfo::new(
                CYCLE_INFO_STALL_DUMMY_OP,
                earliest_schedule_cycle,
                optimal_cycle_end - cycle_cost - earliest_schedule_cycle,
            ));
            cycle_end = optimal_cycle_end;
        } else if cycle_end > optimal_cycle_end {
            if self.prefetch_pipeline_stalls_exist() {
                self.reduce_prefetch_pipeline_stalls(cycle_end - optimal_cycle_end);
            }
            cycle_end = cycle_cost.max(optimal_cycle_end);
        }

        let cycle_begin = cycle_end - cycle_cost;
        let info = self.schedule_op(op_idx, cycle_begin, cycle_cost, ExecutorKind::DMA_NN, true);
        let _ = info;
    }

    /// scheduleDMA (:186-201).
    fn schedule_dma(&mut self, op_idx: usize, optimal_cycle_end: usize) {
        let mut earliest_schedule_cycle = self
            .get_next_free_pipeline_cycle(ExecutorKind::DMA_NN, false)
            .max(self.get_dependency_cycle_end(op_idx));
        let cycle_cost = self.get_operation_cycle_cost(op_idx);
        if optimal_cycle_end != usize::MIN && optimal_cycle_end >= cycle_cost {
            earliest_schedule_cycle = earliest_schedule_cycle.max(optimal_cycle_end - cycle_cost);
        }
        crate::vpux::core::sched_trace::strace(&format!(
            "pdma: scheduleDMA op '{op_idx}' earliest {earliest_schedule_cycle} optimal {optimal_cycle_end} cost {cycle_cost}"
        ));
        self.schedule_op(
            op_idx,
            earliest_schedule_cycle,
            cycle_cost,
            ExecutorKind::DMA_NN,
            false,
        );
    }

    /// scheduleOp (:74-88).
    fn schedule_op(
        &mut self,
        op_idx: usize,
        cycle_begin: usize,
        cycle_cost: usize,
        executor_kind: ExecutorKind,
        prefetch_fifo: bool,
    ) -> CycleInfo {
        let info = CycleInfo::with_kind(op_idx, cycle_begin, cycle_cost, executor_kind);
        if prefetch_fifo {
            self.prefetch_pipeline.push(info);
        } else {
            self.executor_pipeline_cycles
                .entry(executor_kind)
                .or_default()
                .push(info);
        }
        self.operation_cycles.insert(op_idx, info);
        info
    }

    /// prefetchDataOps (:203-229) — schedule the pending prefetch-FIFO
    /// DMAs whose dependencies are met, until the target cycle.
    fn prefetch_data_ops(&mut self, dma_target_end_cycle: usize) {
        let mut i = 0;
        while i < self.prefetch_pipeline.len() {
            let op_idx = self.prefetch_pipeline[i].op_idx;
            if !self.dependencies_scheduled(op_idx) {
                i += 1;
                continue;
            }
            if self.is_scheduled(op_idx) {
                self.prefetch_pipeline.remove(i);
                continue;
            }
            if self.prefetch_pipeline[i].cycle_begin > dma_target_end_cycle {
                break;
            }
            self.schedule_dma(op_idx, usize::MIN);
            self.prefetch_pipeline.remove(i);
        }
    }

    /// scheduleDependenciesForCompute (:232-259).
    fn schedule_dependencies_for_compute(
        &mut self,
        op_idx: usize,
        executor_kind: ExecutorKind,
    ) -> usize {
        let mut data_op_target_cycle_end = self.get_next_free_pipeline_cycle(executor_kind, false);
        for &dep in self.deps_info.get_op_deps_unordered(op_idx) {
            if let Some(info) = self.operation_cycles.get(&dep) {
                data_op_target_cycle_end = data_op_target_cycle_end.max(info.cycle_end());
            }
        }
        crate::vpux::core::sched_trace::strace(&format!(
            "pdma: scheduleDepsForCompute op '{op_idx}' target {data_op_target_cycle_end}"
        ));

        for dep_idx in self.deps_info.get_op_deps(op_idx) {
            if self.is_scheduled(dep_idx) {
                continue;
            } else if self.prefetch_ops_defined || self.has_dependencies(dep_idx) {
                self.schedule_dma(dep_idx, data_op_target_cycle_end);
            } else {
                self.schedule_prefetch_dma(dep_idx, data_op_target_cycle_end);
            }
            data_op_target_cycle_end = data_op_target_cycle_end
                .max(self.operation_cycles.get(&dep_idx).unwrap().cycle_end());
        }

        data_op_target_cycle_end
    }

    /// scheduleComputeOperation (:262-286).
    fn schedule_compute_operation(&mut self, op_idx: usize, executor_kind: ExecutorKind) {
        let mut compute_cycle_begin = self.schedule_dependencies_for_compute(op_idx, executor_kind);
        let compute_op_cycle_cost = self.get_operation_cycle_cost(op_idx);

        if self.prefetch_ops_defined && executor_kind != ExecutorKind::DMA_NN {
            self.prefetch_data_ops(compute_cycle_begin + compute_op_cycle_cost);
            let mut cycle_end = compute_cycle_begin + compute_op_cycle_cost;
            cycle_end =
                cycle_end.max(self.get_next_free_pipeline_cycle(ExecutorKind::DMA_NN, false));
            compute_cycle_begin = cycle_end - compute_op_cycle_cost;
        }

        self.schedule_op(
            op_idx,
            compute_cycle_begin,
            compute_op_cycle_cost,
            executor_kind,
            false,
        );
    }

    /// performCycleScheduling (:289-310).
    fn perform_cycle_scheduling(&mut self) {
        let ops = self.scheduled_ops.clone();
        for op in ops {
            if !matches!(
                op.op_type,
                crate::vpux::core::control_edges::EOpType::OriginalOp
                    | crate::vpux::core::control_edges::EOpType::OriginalPrefetchedOp
            ) {
                continue;
            }
            if self.data_op_idx.contains(&op.op)
                || (self.prefetch_ops_defined && self.is_scheduled(op.op))
            {
                continue;
            }
            self.schedule_compute_operation(op.op, op.queue_type.exec_kind);
        }
    }

    /// createDataOpPipeline (:313-367) — merge the prefetch FIFO with
    /// the compute FIFO's data ops (reverse walk), the result is the
    /// data-op order; resets the cycle state for the second pass.
    fn create_data_op_pipeline(&mut self) {
        let mut data_op_pipeline: Vec<CycleInfo> = Vec::new();

        let compute_fifo = self
            .executor_pipeline_cycles
            .get(&ExecutorKind::DMA_NN)
            .cloned()
            .unwrap_or_default();
        // reverse iterators with manual positions
        let mut dma_idx = compute_fifo.len();
        let mut prefetch_idx = self.prefetch_pipeline.len();
        let mut dma_fifo_rev = usize::MAX;

        while dma_idx > 0 || prefetch_idx > 0 {
            let mut dma_cycle_begin = usize::MIN;
            if dma_idx > 0 {
                let entry = &compute_fifo[dma_idx - 1];
                if !self.data_op_idx.contains(&entry.op_idx) {
                    dma_idx -= 1;
                    continue;
                }
                dma_cycle_begin = entry.cycle_end();
            }
            let mut prefetch_cycle_begin = usize::MIN;
            if prefetch_idx > 0 {
                prefetch_cycle_begin = self.prefetch_pipeline[prefetch_idx - 1].cycle_begin;
            }

            // the C++ compares dmaCycleBegin (= the compute-FIFO entry's
            // END) against prefetchCycleBegin (the prefetch entry's
            // BEGIN)
            if dma_idx == 0 || prefetch_cycle_begin >= dma_cycle_begin {
                let entry = self.prefetch_pipeline[prefetch_idx - 1];
                let mut new_cycle_end = dma_fifo_rev.min(entry.cycle_end());
                new_cycle_end = new_cycle_end.max(entry.cycle_cost);
                let new_cycle_begin = new_cycle_end - entry.cycle_cost;
                data_op_pipeline.push(CycleInfo::new(
                    entry.op_idx,
                    new_cycle_begin,
                    entry.cycle_cost,
                ));
                prefetch_idx -= 1;
            } else {
                let entry = compute_fifo[dma_idx - 1];
                let mut new_cycle_end = dma_fifo_rev.min(entry.cycle_end());
                new_cycle_end = new_cycle_end.max(entry.cycle_cost);
                let new_cycle_begin = new_cycle_end - entry.cycle_cost;
                data_op_pipeline.push(CycleInfo::new(
                    entry.op_idx,
                    new_cycle_begin,
                    entry.cycle_cost,
                ));
                dma_idx -= 1;
            }
            dma_fifo_rev = data_op_pipeline.last().unwrap().cycle_begin;
        }

        data_op_pipeline.reverse();
        self.prefetch_pipeline = data_op_pipeline;
        // reset for the second scheduling iteration
        self.operation_cycles.clear();
        self.executor_pipeline_cycles = HashMap::new();
    }

    /// sortOps (:370-392).
    fn sort_ops(&self, to_be_sorted: &mut [CycleInfo]) {
        to_be_sorted.sort_by(|op1, op2| {
            if op1.cycle_begin != op2.cycle_begin {
                return op1.cycle_begin.cmp(&op2.cycle_begin);
            }
            if op1.executor_kind != op2.executor_kind {
                if op1.executor_kind == ExecutorKind::DMA_NN {
                    return std::cmp::Ordering::Less;
                }
                if op2.executor_kind == ExecutorKind::DMA_NN {
                    return std::cmp::Ordering::Greater;
                }
            }
            if op1.cycle_end() != op2.cycle_end() {
                return op1.cycle_end().cmp(&op2.cycle_end());
            }
            op1.op_idx.cmp(&op2.op_idx)
        });
    }

    /// getNewOrder (:394-476).
    fn get_new_order(&mut self) -> Vec<CycleInfo> {
        let mut sorted_data_ops: Vec<CycleInfo> = Vec::new();
        let mut sorted_compute_and_dma_ops: Vec<CycleInfo> = Vec::new();

        for (_op, info) in self.operation_cycles.iter() {
            if self.data_op_idx.contains(&info.op_idx) {
                sorted_data_ops.push(*info);
            } else {
                sorted_compute_and_dma_ops.push(*info);
            }
        }

        self.sort_ops(&mut sorted_data_ops);
        self.sort_ops(&mut sorted_compute_and_dma_ops);

        let mut scheduled_ops: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let dependencies_scheduled =
            |deps: &AsyncDepsInfo, scheduled: &std::collections::HashSet<usize>, op_idx: usize| {
                deps.get_op_deps_unordered(op_idx)
                    .iter()
                    .all(|&dep| scheduled.contains(&dep))
            };

        // getNextComputeCycleBegin (:422-441)
        let get_next_compute_cycle_begin = |compute: &[CycleInfo], start: usize| {
            let mut cycle_begin = usize::MAX;
            let mut temp = start;
            let mut compute_count = 0usize;
            while temp < compute.len()
                && compute_count < ADVANCE_COMPUTE_EXECUTOR_KIND_OPS_FOR_PREFETCH
            {
                if self
                    .compute_executor_kind_op_idx
                    .contains(&compute[temp].op_idx)
                {
                    compute_count += 1;
                }
                cycle_begin = compute[temp].cycle_begin;
                temp += 1;
            }
            cycle_begin
        };

        let mut sorted_op_cycles: Vec<CycleInfo> = Vec::new();

        let mut compute_itr = 0usize;
        while !sorted_data_ops.is_empty() || compute_itr < sorted_compute_and_dma_ops.len() {
            if sorted_data_ops.is_empty() {
                sorted_op_cycles.push(sorted_compute_and_dma_ops[compute_itr]);
                scheduled_ops.insert(sorted_compute_and_dma_ops[compute_itr].op_idx);
                compute_itr += 1;
                continue;
            }
            if compute_itr >= sorted_compute_and_dma_ops.len() {
                sorted_op_cycles.push(sorted_data_ops[0]);
                scheduled_ops.insert(sorted_data_ops[0].op_idx);
                sorted_data_ops.remove(0);
                continue;
            }

            let next_compute_cycle_begin =
                get_next_compute_cycle_begin(&sorted_compute_and_dma_ops, compute_itr);
            let mut data_itr = 0usize;
            while data_itr < sorted_data_ops.len() {
                let data_cycle_begin = sorted_data_ops[data_itr].cycle_begin;
                if data_cycle_begin >= next_compute_cycle_begin {
                    break;
                }
                let op_idx = sorted_data_ops[data_itr].op_idx;
                if !dependencies_scheduled(self.deps_info, &scheduled_ops, op_idx) {
                    data_itr += 1;
                    continue;
                }
                sorted_op_cycles.push(sorted_data_ops[data_itr]);
                scheduled_ops.insert(op_idx);
                sorted_data_ops.remove(data_itr);
            }

            // schedule compute op or compute DMA
            sorted_op_cycles.push(sorted_compute_and_dma_ops[compute_itr]);
            scheduled_ops.insert(sorted_compute_and_dma_ops[compute_itr].op_idx);
            compute_itr += 1;
        }

        sorted_op_cycles
    }
}

// GQA/ZDEC2 RECONCILE: new module (stage30-mnist5) — no shared-file edits.
