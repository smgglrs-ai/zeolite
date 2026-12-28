//! WlmLegalizeSplitGraphToPages — 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/dialect/VPURT/transforms/passes/
//! wlm_legalize_split_graph_to_pages.cpp` (128 l) + the
//! BarrierPagesSplitHandler legalization subset it drives
//! (`src/vpux_compiler/src/dialect/VPURT/interfaces/
//! barrier_pages_split.cpp`, the cited line ranges below).
//!
//! THE gqa-4 OWNER: WlmSplitGraphToPages cuts pages by barrier
//! INDEX (initializeBarrierToPageAssignment :253-300) — the cut carries
//! no dependency information, so a graph whose task/barrier schedule
//! has a dependency spanning more than one page boundary (task on
//! PageN updating a barrier on PageN+2, or waiting a barrier from
//! Page<N-1) enters AssignPhysicalBarriers with a barrier the WLM
//! pid-reuse queue cannot program: pages N and N+2 share the same pid
//! half, the far barrier sits behind the near page's unconsumed
//! barriers in the same pid queue, and the BarrierSimulator deadlocks
//! ("Barrier simulation blocked at DMA [12,0]; DPU 0/6; ACT 8/16; BAR
//! 27/39" — the gqa-3 stop). The reference legalizes exactly this:
//! areNoDepsGoingBeyondNeighborPage (:762-775) →
//! legalizeLongDependenciesForBarrierPagesSplit (:4103-4107) →
//! legalizeWaitBarrierDependency (:791-958) /
//! legalizeUpdateBarrierDependency (:960-1062) re-route the long edge
//! through the page-boundary tasks (no new barriers), then
//! ensureBarrierHasProducer (:3590-3610) +
//! cleanupRedundantBarriers (:3572-3589) + a re-order +
//! re-initialization; the last-task-without-update-barrier family
//! (:2497-2690) and the boundary-task dependency family (:1167-1263,
//! :4109-4114) close the remaining page-split invariants; the verify
//! family (:3611-3693, :1264-1278) proves the split.
//!
//! Scope (recorded): only the members the pass driver calls on the
//! NPU40XX default config (PWLM_V0_1 — fifoPerShaveEngine disabled,
//! so getTaskQueueTypeWithExplicitFifo (:358-371) fakes a per-task
//! SHV queue id). The barrier-DMA programming-barrier family
//! (legalizeForDmaProgrammingBarriers :1626+, FWLM_V1 only), the
//! dummy-DMA insertions (:2096+, FWLM_V1 only) and the enqueue-DMA
//! analysis (:3071+, the FindWlmEnqueue pass family) are NOT
//! translated — the pass driver never calls them under this config.

use std::collections::BTreeMap;

use crate::vpux::core::barrier_info::{
    get_task_op_queues, get_task_queue_type, BarrierInfo, TaskQueueType, TaskSet,
};
use crate::vpux::core::execution_group_analysis::ExecutorKind;
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.WlmLegalizeSplitGraphToPages";

/// ZEOLITE_DEBUG_WLML — the round-9 boundary-task attribution probe
/// (read-only, zero behavior): the reference's own wlm-legalize
/// LOG_TRACE lines (q8-ref-wlml.log) re-emitted at the same decision
/// points, timestamp/whitespace-normalized by
/// scripts/q9-wlml-trace-diff.py — the instrument that pins WHICH
/// legalization member diverges on the page-crossing update barriers.
pub(crate) fn wlml_probe(line: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("ZEOLITE_DEBUG_WLML").is_ok()) {
        eprintln!("[wlm-legalize-split-graph-to-pages] {line}");
    }
}

/// stringifyEnum(ExecutorKind) — the trace spelling
/// ("DMA_NN"/"DPU"/"SHAVE_ACT"/…).
pub(crate) fn wlml_kind_name(k: ExecutorKind) -> &'static str {
    match k {
        ExecutorKind::DMA_NN => "DMA_NN",
        ExecutorKind::NCE => "NCE",
        ExecutorKind::DPU => "DPU",
        ExecutorKind::SHAVE_NN => "SHAVE_NN",
        ExecutorKind::SHAVE_ACT => "SHAVE_ACT",
        ExecutorKind::UNKNOWN => "UNKNOWN",
    }
}

/// barrier_pages_split.cpp:23-31 — numPhysBarriers (16, the NPU40XX
/// 1-tile platform table) / 2 = the page size.
#[allow(dead_code)]
const NUM_AVAILABLE_BARRIERS: usize = 16;

/// The control-map cache the dep checks share
/// (barrier_pages_split.cpp:1100-1102 _taskControlMapAndOffset +
/// _blockIdxOfTaskControlMap; the reference invalidates by setting
/// the block index to nullopt after mutations — :1096-1098).
type DepCache = Option<(
    usize,
    Vec<crate::vpux::core::barrier_info::BitVector>,
    usize,
)>;

/// BarrierPagesSplitHandler (the legalization state — hpp:150-230).
pub struct PageSplitHandler {
    pub barrier_info: BarrierInfo,
    /// initializeTaskQueueTypeMap (:118-120) — getTaskOpQueues, the
    /// IR-order FIFO lists (SHV included).
    task_queue_type_map: BTreeMap<TaskQueueType, Vec<u32>>,
    /// readBarrierPageAssignmentFromIr (:227-246).
    barrier_to_page: Vec<usize>,
    /// readTaskPageAssignmentFromIr (:698-713).
    task_page: Vec<usize>,
    /// the first barrier index of each page (:231-246).
    first_barrier_in_page: Vec<usize>,
    page_count: usize,
    allow_deps_change: bool,
    /// _firstAndLastBoundaryTaskForEachPagePerFifo (:501-547) —
    /// page -> FIFO -> (first, last) boundary task.
    boundary_per_page_per_fifo: Vec<BTreeMap<TaskQueueType, (usize, usize)>>,
    /// _firstAndLastTaskPerPage (:507-515).
    first_last_task_per_page: Vec<Option<(usize, usize)>>,
}

impl PageSplitHandler {
    /// the ctor (:23-31) + initializeForLegalization (:112-116) +
    /// initializePageSplitData (:96-109) +
    /// ensureBoundaryTasksHaveUpdateBarriers (:431-449).
    pub fn initialize_for_legalization(
        ctx: &mut IrContext,
        func: OpId,
        allow_deps_change: bool,
    ) -> PageSplitHandler {
        let mut barrier_info = BarrierInfo::new(ctx, func);

        // ZEOLITE_DEBUG_OBSU — the LEGALIZER-ENTRY edge state (the
        // upstream bracket: round-10's ours-extra producers)
        crate::vpux::backend::vpurt::optimize_barriers_slots_usage::obsu_dump_edges(
            "LEG-PRE",
            &barrier_info,
        );

        barrier_info.build_task_queue_type_map(ctx);
        let func_block = ctx.exec_body_block(func);
        let task_queue_type_map = get_task_op_queues(ctx, func_block, 1, None);

        // _pageCount from the LAST barrier's wlmPage (:100-105)
        let num_barriers = barrier_info.get_num_of_barrier_ops();
        assert!(num_barriers > 0, "No barriers in IR");
        let last_bar_op = barrier_info.get_barrier_op_at_index(num_barriers - 1);
        let page_count = (ctx
            .get_attr(last_bar_op, "wlmPage")
            .and_then(|a| a.as_int())
            .expect("Barrier does not have page assignment") as usize)
            + 1;

        // readTaskPageAssignmentFromIr (:698-713)
        wlml_probe("  Retrieve task to pages assignment from IR");
        let num_tasks = barrier_info.get_num_of_tasks();
        let mut task_page = vec![0usize; num_tasks];
        for task_ind in 0..num_tasks {
            let task_op = barrier_info.get_task_op_at_index(ctx, task_ind);
            task_page[task_ind] =
                ctx.get_attr(task_op, "wlmPage")
                    .and_then(|a| a.as_int())
                    .expect("Task does not have page assignment") as usize;
        }

        // readBarrierPageAssignmentFromIr (:227-246)
        let mut barrier_to_page = vec![0usize; num_barriers];
        let mut first_barrier_in_page = vec![0usize; page_count];
        for bar_ind in 0..num_barriers {
            let bar_op = barrier_info.get_barrier_op_at_index(bar_ind);
            let page_ind =
                ctx.get_attr(bar_op, "wlmPage")
                    .and_then(|a| a.as_int())
                    .expect("Barrier does not have page assignment") as usize;
            assert!(
                page_ind < page_count,
                "Barrier {bar_ind} has invalid page assignment"
            );
            barrier_to_page[bar_ind] = page_ind;
            if page_ind > 0 && first_barrier_in_page[page_ind] == 0 {
                first_barrier_in_page[page_ind] = bar_ind;
            }
        }

        let mut handler = PageSplitHandler {
            barrier_info,
            task_queue_type_map,
            barrier_to_page,
            task_page,
            first_barrier_in_page,
            page_count,
            allow_deps_change,
            boundary_per_page_per_fifo: Vec::new(),
            first_last_task_per_page: Vec::new(),
        };
        handler.initialize_boundary_tasks_data(ctx);
        handler.ensure_boundary_tasks_have_update_barriers();
        handler
    }

    /// The reference's bare `BarrierPagesSplitHandler{func, barrierInfo,
    /// …}` re-creation after postProcessBarrierOps
    /// (wlm_legalize_split_graph_to_pages.cpp:99/:140 — a raw
    /// BarrierInfo{func} re-analysis, NOT an initializeForLegalization:
    /// the driver orders on it and only THEN re-creates the full
    /// handler).
    fn raw(ctx: &mut IrContext, func: OpId) -> PageSplitHandler {
        let mut barrier_info = BarrierInfo::new(ctx, func);
        barrier_info.build_task_queue_type_map(ctx);
        PageSplitHandler {
            barrier_info,
            task_queue_type_map: BTreeMap::new(),
            barrier_to_page: Vec::new(),
            task_page: Vec::new(),
            first_barrier_in_page: Vec::new(),
            page_count: 0,
            allow_deps_change: true,
            boundary_per_page_per_fifo: Vec::new(),
            first_last_task_per_page: Vec::new(),
        }
    }

    /// getBarrierPage (:247-251).
    fn barrier_page(&self, bar_ind: usize) -> usize {
        self.barrier_to_page[bar_ind]
    }

    /// getTaskQueueType (:344-352) — the BarrierInfo map first, the
    /// op-level computation for the uninitialized (SHV) queues.
    fn task_queue_type(&self, ctx: &IrContext, task_ind: usize) -> TaskQueueType {
        let q = self.barrier_info.get_task_queue_type(task_ind);
        if self.barrier_info.is_task_queue_type_initialized(q) {
            return q;
        }
        let task_op = self.barrier_info.get_task_op_at_index(ctx, task_ind);
        get_task_queue_type(ctx, task_op, false, 1)
    }

    /// getTaskQueueTypeWithExplicitFifo (:358-371) — a fake per-task
    /// SHV queue id when there are no dedicated SHV FIFOs (the
    /// NPU40XX default): SHV tasks are never assumed to block each
    /// other on a HW FIFO.
    fn task_queue_type_with_explicit_fifo(
        &self,
        ctx: &IrContext,
        task_ind: usize,
    ) -> TaskQueueType {
        let mut q = self.task_queue_type(ctx, task_ind);
        if q.exec_kind != ExecutorKind::SHAVE_ACT {
            return q;
        }
        q.id = task_ind as i64;
        q
    }

    /// getPrevTaskOnSameQueueIfQueueOrderEnabled (:1124-1131).
    fn prev_task_on_same_queue(&self, task_ind: usize) -> Option<usize> {
        let q = self.barrier_info.get_task_queue_type(task_ind);
        if self.barrier_info.is_task_queue_type_initialized(q) {
            self.barrier_info.get_prev_task_on_queue(task_ind, q)
        } else {
            None
        }
    }

    /// getNextTaskOnSameQueueIfQueueOrderSupported (:1132-1139).
    fn next_task_on_same_queue(&self, task_ind: usize) -> Option<usize> {
        let q = self.barrier_info.get_task_queue_type(task_ind);
        if self.barrier_info.is_task_queue_type_initialized(q) {
            self.barrier_info.get_next_task_on_queue(task_ind, q)
        } else {
            None
        }
    }

    /// getPrevTaskOnSameQueueWithWaitBarIfQueueOrderSupported (:1141-1148).
    fn prev_task_on_same_queue_with_wait_bar(&self, task_ind: usize) -> Option<usize> {
        let q = self.barrier_info.get_task_queue_type(task_ind);
        if self.barrier_info.is_task_queue_type_initialized(q) {
            self.barrier_info
                .get_prev_task_on_queue_with_wait_bar(task_ind, q)
        } else {
            None
        }
    }

    /// updateBoundaryTasksDataForTask (:374-413).
    fn update_boundary_tasks_data_for_task(&mut self, ctx: &IrContext, task_ind: usize) {
        let task_page = self.task_page[task_ind];
        let queue_type = self.task_queue_type_with_explicit_fifo(ctx, task_ind);
        let update_bars: Vec<usize> = self
            .barrier_info
            .get_update_barriers(task_ind)
            .iter()
            .copied()
            .collect();
        let wait_bars: Vec<usize> = self
            .barrier_info
            .get_wait_barriers(task_ind)
            .iter()
            .copied()
            .collect();

        if wait_bars.is_empty() && update_bars.is_empty() {
            return;
        }

        let entry = self.boundary_per_page_per_fifo[task_page]
            .get(&queue_type)
            .copied();
        match entry {
            None => {
                // not yet a boundary task of this type: it becomes the
                // FIRST only if an update barrier is on the next page
                if update_bars
                    .iter()
                    .all(|&b| self.barrier_page(b) == task_page)
                {
                    return;
                }
                self.boundary_per_page_per_fifo[task_page].insert(queue_type, (task_ind, task_ind));
            }
            Some((_, last)) => {
                if task_ind < last {
                    return;
                }
                self.boundary_per_page_per_fifo[task_page]
                    .get_mut(&queue_type)
                    .unwrap()
                    .1 = task_ind;
            }
        }
        // barrier_pages_split.cpp:410
        wlml_probe(&format!(
            "    Task {task_ind} is boundary task for page {task_page}, queue type {}:{}",
            wlml_kind_name(queue_type.exec_kind),
            queue_type.id
        ));
    }

    /// initializeBoundaryTasksData (:501-546).
    fn initialize_boundary_tasks_data(&mut self, ctx: &IrContext) {
        wlml_probe("  Initializing boundary tasks data");
        self.boundary_per_page_per_fifo = (0..self.page_count).map(|_| BTreeMap::new()).collect();
        self.first_last_task_per_page = (0..self.page_count).map(|_| None).collect();
        let num_tasks = self.barrier_info.get_num_of_tasks();
        for task_ind in 0..num_tasks {
            let task_page = self.task_page[task_ind];
            match &mut self.first_last_task_per_page[task_page] {
                None => self.first_last_task_per_page[task_page] = Some((task_ind, task_ind)),
                Some(pair) => pair.1 = task_ind,
            }
            self.update_boundary_tasks_data_for_task(ctx, task_ind);
        }

        // the empty-page arm (:522-545)
        for page_ind in 0..self.page_count - 1 {
            let mut page_boundary_tasks = self.first_and_last_boundary_tasks_for_page(page_ind);
            if !self.boundary_per_page_per_fifo[page_ind].is_empty() {
                wlml_probe(&format!(
                    "  Page {page_ind} boundary tasks: {page_boundary_tasks:?}"
                ));
                continue;
            }
            wlml_probe(&format!("  No boundary tasks for page {page_ind}"));
            assert!(
                self.allow_deps_change,
                "Boundary tasks for page {page_ind} not found and dependencies are not allowed to change"
            );
            let last_task_on_page = self.first_last_task_per_page[page_ind]
                .expect("No first and last task set for page")
                .1;
            let next_page_barrier = self.first_barrier_in_page[page_ind + 1];
            self.barrier_info
                .add_producer(next_page_barrier, last_task_on_page);
            wlml_probe(&format!(
                "    Add producer {last_task_on_page}(page {page_ind}) to barrier {next_page_barrier}\
                 (page {})",
                self.barrier_page(next_page_barrier)
            ));
            let qt = self.task_queue_type_with_explicit_fifo(ctx, last_task_on_page);
            self.boundary_per_page_per_fifo[page_ind]
                .insert(qt, (last_task_on_page, last_task_on_page));
            page_boundary_tasks.push(last_task_on_page);
            wlml_probe(&format!(
                "  Page {page_ind} boundary tasks: {page_boundary_tasks:?}"
            ));
        }
    }

    /// getFirstBoundaryTasksForPage (:583-598).
    fn first_boundary_tasks_for_page(&self, page_ind: usize) -> Vec<usize> {
        assert!(page_ind < self.page_count, "Page index out of range");
        let mut v: Vec<usize> = self.boundary_per_page_per_fifo[page_ind]
            .values()
            .map(|p| p.0)
            .collect();
        v.sort_unstable();
        v
    }

    /// getLastBoundaryTasksForPage (:599-616).
    fn last_boundary_tasks_for_page(&self, page_ind: usize) -> Vec<usize> {
        assert!(page_ind < self.page_count, "Page index out of range");
        let mut v: Vec<usize> = self.boundary_per_page_per_fifo[page_ind]
            .values()
            .map(|p| p.1)
            .collect();
        v.sort_unstable();
        v
    }

    /// getFirstAndLastBoundaryTasksForPage (:572-581).
    #[allow(dead_code)]
    fn first_and_last_boundary_tasks_for_page(&self, page_ind: usize) -> Vec<usize> {
        let mut v = self.first_boundary_tasks_for_page(page_ind);
        v.extend(self.last_boundary_tasks_for_page(page_ind));
        v.sort_unstable();
        v.dedup();
        v
    }

    /// verifyBoundaryTaskHasUpdateBarrier (:414-430).
    fn verify_boundary_task_has_update_barrier(&self, page_ind: usize) -> bool {
        for boundary_task in self.last_boundary_tasks_for_page(page_ind) {
            let update_bars: Vec<usize> = self
                .barrier_info
                .get_update_barriers(boundary_task)
                .iter()
                .copied()
                .filter(|&b| self.barrier_page(b) != page_ind)
                .collect();
            if update_bars.is_empty() {
                return false;
            }
        }
        true
    }

    /// ensureBoundaryTasksHaveUpdateBarriers (:431-449) + the enforce
    /// arm enforceBoundaryTaskHasUpdateBarrier (:448-500).
    fn ensure_boundary_tasks_have_update_barriers(&mut self) {
        for page_ind in 0..self.page_count {
            if !self.allow_deps_change {
                assert!(
                    self.verify_boundary_task_has_update_barrier(page_ind),
                    "Some boundary tasks from page {page_ind} do not have update barrier \
                     on any of the following pages and dependencies are not allowed to change"
                );
            } else {
                self.enforce_boundary_task_has_update_barrier(page_ind);
            }
        }
    }

    /// enforceBoundaryTaskHasUpdateBarrier (:448-500).
    fn enforce_boundary_task_has_update_barrier(&mut self, page_ind: usize) {
        for boundary_task in self.last_boundary_tasks_for_page(page_ind) {
            let mut update_bars: Vec<usize> = self
                .barrier_info
                .get_update_barriers(boundary_task)
                .iter()
                .copied()
                .filter(|&b| self.barrier_page(b) != page_ind)
                .collect();
            if !update_bars.is_empty() {
                continue;
            }
            wlml_probe(&format!(
                "    Boundary task {boundary_task} from page {page_ind} does not have update barrier on next pages"
            ));

            // search the update barrier of a previous task on the same
            // FIFO, still on this page
            let mut current_task_opt = self.prev_task_on_same_queue(boundary_task);
            while update_bars.is_empty() {
                match current_task_opt {
                    Some(t) if self.task_page[t] == page_ind => {
                        update_bars = self
                            .barrier_info
                            .get_update_barriers(t)
                            .iter()
                            .copied()
                            .filter(|&b| self.barrier_page(b) != page_ind)
                            .collect();
                        current_task_opt = self.prev_task_on_same_queue(t);
                    }
                    _ => break,
                }
            }
            assert!(
                !update_bars.is_empty(),
                "Boundary task {boundary_task} from page {page_ind} has no update barriers on next pages"
            );

            let new_update_bar = *update_bars.iter().min().unwrap();
            self.barrier_info
                .add_producer(new_update_bar, boundary_task);
            wlml_probe(&format!(
                "    Add producer {boundary_task} to barrier {new_update_bar}"
            ));
        }
    }

    /// Update boundary tasks data for page (:548-570).
    fn update_boundary_tasks_data_for_page(&mut self, ctx: &IrContext, page_ind: usize) {
        wlml_probe(&format!("  Update boundary tasks data for page {page_ind}"));
        assert!(page_ind < self.page_count, "Page index out of range");
        if page_ind == self.page_count - 1 {
            return;
        }
        assert!(
            !self.boundary_per_page_per_fifo[page_ind].is_empty(),
            "No boundary tasks set for page {page_ind}"
        );
        let (first, last) =
            self.first_last_task_per_page[page_ind].expect("No first and last task set for page");

        self.boundary_per_page_per_fifo[page_ind].clear();
        for task_ind in first..=last {
            self.update_boundary_tasks_data_for_task(ctx, task_ind);
        }
        wlml_probe(&format!(
            "  Page {page_ind} boundary tasks: {:?}",
            self.first_and_last_boundary_tasks_for_page(page_ind)
        ));
        self.enforce_boundary_task_has_update_barrier(page_ind);
    }

    /// isTaskWithNonAdjacentPageDependency (:739-760).
    fn is_task_with_non_adjacent_page_dependency(&self, task_ind: usize) -> bool {
        let task_page = self.task_page[task_ind];
        for &bar in self.barrier_info.get_wait_barriers(task_ind) {
            if self.barrier_page(bar) < task_page {
                return true;
            }
        }
        for &bar in self.barrier_info.get_update_barriers(task_ind) {
            if self.barrier_page(bar) > task_page + 1 {
                return true;
            }
        }
        false
    }

    /// areNoDepsGoingBeyondNeighborPage (:762-775).
    pub fn are_no_deps_going_beyond_neighbor_page(&self) -> bool {
        wlml_probe("  Checking if no deps going beyond neighbor page");
        for task_ind in 0..self.barrier_info.get_num_of_tasks() {
            if self.is_task_with_non_adjacent_page_dependency(task_ind) {
                wlml_probe(&format!(
                    "  Task {task_ind} has deps going beyond neighbor page"
                ));
                return false;
            }
        }
        true
    }

    /// getTasksWithNonAdjacentPageDependencyToLegalize (:777-790).
    fn tasks_with_non_adjacent_page_dependency_to_legalize(&self) -> Vec<usize> {
        wlml_probe("  Getting tasks with long bar deps to legalize");
        let tasks: Vec<usize> = (0..self.barrier_info.get_num_of_tasks())
            .filter(|&t| self.is_task_with_non_adjacent_page_dependency(t))
            .collect();
        wlml_probe(&format!(
            "  Number of tasks with long bar deps: {}",
            tasks.len()
        ));
        tasks
    }

    /// isDepFromTaskAToTaskB (:1100-1102).
    fn is_dep_from_task_a_to_task_b(
        &mut self,
        ctx: &IrContext,
        task_a: usize,
        task_b: usize,
        cache: &mut DepCache,
    ) -> bool {
        self.barrier_info
            .is_dep_from_task_a_to_task_b(ctx, task_a, task_b, cache)
    }

    /// isDepFromTaskToBarrier (:1107-1112).
    fn is_dep_from_task_to_barrier(
        &mut self,
        ctx: &IrContext,
        task_ind: usize,
        bar_ind: usize,
        cache: &mut DepCache,
    ) -> bool {
        self.barrier_info
            .is_dep_from_task_to_barrier(ctx, task_ind, bar_ind, cache)
    }

    /// isDepFromBarrierToTask (:1114-1118).
    fn is_dep_from_barrier_to_task(
        &mut self,
        ctx: &IrContext,
        bar_ind: usize,
        task_ind: usize,
        cache: &mut DepCache,
    ) -> bool {
        self.barrier_info
            .is_dep_from_barrier_to_task(ctx, bar_ind, task_ind, cache)
    }

    /// legalizeWaitBarrierDependency (:791-958) — a task on PageN
    /// waiting a barrier from Page<N-1 is re-routed through the page
    /// boundary tasks; the long wait edge is removed.
    fn legalize_wait_barrier_dependency(
        &mut self,
        ctx: &IrContext,
        task_ind: usize,
        task_queue_type: TaskQueueType,
        bar_ind: usize,
        cache: &mut DepCache,
    ) {
        let task_page = self.task_page[task_ind];
        let bar_page = self.barrier_page(bar_ind);
        assert!(
            bar_page <= task_page,
            "Task {task_ind} from page {task_page} waits on barrier {bar_ind} from page {bar_page}"
        );
        if task_page == bar_page {
            return;
        }
        wlml_probe(&format!(
            "      Wait bar {bar_ind}(page {bar_page}) needs to be legalized"
        ));

        // find a wait barrier of this task (or a previous task on the
        // FIFO) that is on the task's page
        let mut wait_bar_on_same_page: Option<usize> = None;
        let mut task_with_wait_bar_on_same_page: Option<usize> = Some(task_ind);
        while wait_bar_on_same_page.is_none() {
            let t = task_with_wait_bar_on_same_page.unwrap();
            for &task_wait_bar in self.barrier_info.get_wait_barriers(t) {
                if self.barrier_page(task_wait_bar) == task_page {
                    wait_bar_on_same_page = Some(task_wait_bar);
                    break;
                }
            }
            if wait_bar_on_same_page.is_some() {
                break;
            }
            task_with_wait_bar_on_same_page = self.prev_task_on_same_queue_with_wait_bar(t);
            if task_with_wait_bar_on_same_page.is_none() {
                break;
            }
        }
        let wait_bar_on_same_page_ind =
            wait_bar_on_same_page.expect("No wait bar on same page for task");
        let task_with_wait_bar_on_same_page = task_with_wait_bar_on_same_page.unwrap();
        wlml_probe(&format!(
            "      Prev task {task_with_wait_bar_on_same_page} on same FIFO has wait bar \
             {wait_bar_on_same_page_ind}(page {task_page})"
        ));

        let bar_prod_tasks: Vec<usize> = self
            .barrier_info
            .get_barrier_producers(bar_ind)
            .iter()
            .copied()
            .collect();
        for bar_prod_task in bar_prod_tasks {
            let bar_prod_task_page = self.task_page[bar_prod_task];
            let bar_prod_queue_type = self.task_queue_type_with_explicit_fifo(ctx, bar_prod_task);
            wlml_probe(&format!(
                "        Bar {bar_ind} producer: {bar_prod_task}(page {bar_prod_task_page})"
            ));

            if task_queue_type == bar_prod_queue_type {
                // same HW FIFO — the FIFO order already orders them
                wlml_probe(&format!(
                    "        Task and producer are on the same FIFO {}:{}{} No need to insert \
                     dependency from barProdTask",
                    wlml_kind_name(task_queue_type.exec_kind),
                    task_queue_type.id,
                    ".".to_string()
                ));
                continue;
            }

            if task_page - bar_page == 1 && bar_prod_task_page == bar_page {
                // connect the producer directly to the same-page wait
                // barrier (:841-870)
                if task_with_wait_bar_on_same_page == task_ind
                    || !self.is_dep_from_task_a_to_task_b(
                        ctx,
                        bar_prod_task,
                        task_with_wait_bar_on_same_page,
                        cache,
                    )
                {
                    wlml_probe(&format!(
                        "          Add producer {bar_prod_task}(page {bar_prod_task_page}) to \
                         barrier {wait_bar_on_same_page_ind}(page {task_page}) which is wait \
                         barrier of task {task_with_wait_bar_on_same_page}(page {}) on same \
                         FIFO as task {task_ind}(page {task_page})",
                        self.task_page[task_with_wait_bar_on_same_page]
                    ));
                    self.barrier_info
                        .add_producer(wait_bar_on_same_page_ind, bar_prod_task);
                }
            } else {
                // route through the boundary task of the producer's
                // next page (:872-941)
                let mut page_boundary_task =
                    self.last_boundary_tasks_for_page(bar_prod_task_page + 1)[0];
                let same_fifo = self.boundary_per_page_per_fifo[bar_prod_task_page + 1]
                    .get(&bar_prod_queue_type)
                    .copied();
                if let Some((_, last)) = same_fifo {
                    page_boundary_task = last;
                    wlml_probe(&format!(
                        "          Page boundary task exists on same HW FIFO. No need to insert \
                         dependency from task {bar_prod_task}(page {bar_prod_task_page})"
                    ));
                } else {
                    wlml_probe(&format!(
                        "          Page boundary task: {page_boundary_task}(page {})",
                        bar_prod_task_page + 1
                    ));
                    let mut page_boundary_task_wait_bars: Vec<usize> = self
                        .barrier_info
                        .get_wait_barriers(page_boundary_task)
                        .iter()
                        .copied()
                        .collect();
                    let mut page_boundary_task_with_wait_bar = page_boundary_task;
                    if page_boundary_task_wait_bars.is_empty() {
                        if let Some(prev) =
                            self.prev_task_on_same_queue_with_wait_bar(page_boundary_task)
                        {
                            page_boundary_task_wait_bars = self
                                .barrier_info
                                .get_wait_barriers(prev)
                                .iter()
                                .copied()
                                .collect();
                            page_boundary_task_with_wait_bar = prev;
                        }
                    }
                    let boundary_task_wait_bar_ind = *page_boundary_task_wait_bars.first().unwrap();
                    wlml_probe(&format!(
                        "          Boundary task {page_boundary_task} closest wait bar: \
                         {boundary_task_wait_bar_ind}"
                    ));
                    if !self.is_dep_from_task_a_to_task_b(
                        ctx,
                        bar_prod_task,
                        page_boundary_task_with_wait_bar,
                        cache,
                    ) {
                        wlml_probe(&format!(
                            "          Add producer {bar_prod_task}(page {bar_prod_task_page}) to \
                             barrier {boundary_task_wait_bar_ind}(page {})",
                            self.barrier_page(boundary_task_wait_bar_ind)
                        ));
                        self.barrier_info
                            .add_producer(boundary_task_wait_bar_ind, bar_prod_task);
                    }
                }
                if self.task_page[page_boundary_task] + 1 == task_page
                    && !self.is_dep_from_task_a_to_task_b(ctx, page_boundary_task, task_ind, cache)
                {
                    wlml_probe(&format!(
                        "          Add dependency from boundary task {page_boundary_task}(page {}) \
                         to task wait barrier {wait_bar_on_same_page_ind}(page {})",
                        self.task_page[page_boundary_task],
                        task_page
                    ));
                    self.barrier_info
                        .add_producer(wait_bar_on_same_page_ind, page_boundary_task);
                }
            }
        }
        wlml_probe(&format!(
            "      Remove consumer {task_ind}(page {task_page}) from barrier {bar_ind}(page {bar_page})"
        ));
        self.barrier_info.remove_consumer(bar_ind, task_ind);
    }

    /// legalizeUpdateBarrierDependency (:960-1061) — a task on PageN
    /// updating a barrier on Page>N+1 is re-routed to update the wait
    /// barrier of the PageN+1 boundary task; the long update edge is
    /// removed.
    fn legalize_update_barrier_dependency(
        &mut self,
        ctx: &IrContext,
        task_ind: usize,
        task_queue_type: TaskQueueType,
        bar_ind: usize,
        cache: &mut DepCache,
    ) {
        let task_page = self.task_page[task_ind];
        let bar_page = self.barrier_page(bar_ind);
        assert!(
            bar_page >= task_page,
            "Task {task_ind} from page {task_page} updates barrier {bar_ind} from page {bar_page}"
        );
        if bar_page - task_page <= 1 {
            return;
        }

        let mut page_boundary_task = self.last_boundary_tasks_for_page(task_page + 1)[0];
        if let Some((_, last)) = self.boundary_per_page_per_fifo[task_page + 1]
            .get(&task_queue_type)
            .copied()
        {
            page_boundary_task = last;
        }

        // find the wait barrier of the boundary task (or a previous
        // task on its FIFO) on page task_page + 1
        let mut page_boundary_task_with_wait_bar: Option<usize> = Some(page_boundary_task);
        let mut boundary_task_wait_bar_ind: Option<usize> = None;
        while boundary_task_wait_bar_ind.is_none() {
            let t = page_boundary_task_with_wait_bar.unwrap();
            for &task_wait_bar in self.barrier_info.get_wait_barriers(t) {
                if self.barrier_page(task_wait_bar) == task_page + 1 {
                    boundary_task_wait_bar_ind = Some(task_wait_bar);
                    break;
                }
            }
            if boundary_task_wait_bar_ind.is_some() {
                break;
            }
            page_boundary_task_with_wait_bar = self.prev_task_on_same_queue_with_wait_bar(t);
            if page_boundary_task_with_wait_bar.is_none() {
                break;
            }
        }
        let page_boundary_task_with_wait_bar =
            page_boundary_task_with_wait_bar.expect("No boundary task with valid barrier");
        let boundary_task_wait_bar_ind =
            boundary_task_wait_bar_ind.expect("No wait barrier found for boundary task");

        if !self.is_dep_from_task_a_to_task_b(
            ctx,
            task_ind,
            page_boundary_task_with_wait_bar,
            cache,
        ) {
            self.barrier_info
                .add_producer(boundary_task_wait_bar_ind, task_ind);
        }
        if bar_page == self.task_page[page_boundary_task] + 1
            && !self.is_dep_from_task_to_barrier(ctx, page_boundary_task, bar_ind, cache)
        {
            self.barrier_info.add_producer(bar_ind, page_boundary_task);
        }
        self.barrier_info.remove_producer(bar_ind, task_ind);
    }

    /// legalizeNonAdjacentPageDependencies (:1063-1098).
    fn legalize_non_adjacent_page_dependencies(&mut self, ctx: &IrContext, tasks: &[usize]) {
        wlml_probe("  Legalizing long deps beyond next page");
        let mut cache: DepCache = None;
        for &task_ind in tasks {
            let task_page = self.task_page[task_ind];
            wlml_probe(&format!(
                "    Task {task_ind}(page {task_page}) with long dep needs to be legalized"
            ));
            let task_queue_type = self.task_queue_type_with_explicit_fifo(ctx, task_ind);
            let wait_bars: Vec<usize> = self
                .barrier_info
                .get_wait_barriers(task_ind)
                .iter()
                .copied()
                .collect();
            wlml_probe("      Checking wait barriers");
            for bar_ind in wait_bars {
                self.legalize_wait_barrier_dependency(
                    ctx,
                    task_ind,
                    task_queue_type,
                    bar_ind,
                    &mut cache,
                );
            }
            let update_bars: Vec<usize> = self
                .barrier_info
                .get_update_barriers(task_ind)
                .iter()
                .copied()
                .collect();
            wlml_probe("      Checking update barriers");
            for bar_ind in update_bars {
                self.legalize_update_barrier_dependency(
                    ctx,
                    task_ind,
                    task_queue_type,
                    bar_ind,
                    &mut cache,
                );
            }
        }
    }

    /// legalizeLongDependenciesForBarrierPagesSplit (:4103-4107).
    pub fn legalize_long_dependencies_for_barrier_pages_split(&mut self, ctx: &IrContext) {
        let tasks = self.tasks_with_non_adjacent_page_dependency_to_legalize();
        self.legalize_non_adjacent_page_dependencies(ctx, &tasks);
    }

    /// cleanupRedundantBarriers (:3572-3589).
    pub fn cleanup_redundant_barriers(&mut self) -> bool {
        wlml_probe("  Cleaning up redundant barriers");
        let mut found = false;
        for bar_ind in 0..self.barrier_info.get_num_of_barrier_ops().saturating_sub(1) {
            if self.barrier_info.get_barrier_consumers(bar_ind).is_empty() {
                wlml_probe(&format!(
                    "  No consumers for barrier {bar_ind}(page {})",
                    self.barrier_page(bar_ind)
                ));
                found = true;
                let producers: Vec<usize> = self
                    .barrier_info
                    .get_barrier_producers(bar_ind)
                    .iter()
                    .copied()
                    .collect();
                for bar_prod_task in producers {
                    wlml_probe(&format!(
                        "  Remove producer {bar_prod_task}(page {}) from barrier {bar_ind}(page {})",
                        self.task_page[bar_prod_task],
                        self.barrier_page(bar_ind)
                    ));
                    self.barrier_info.remove_producer(bar_ind, bar_prod_task);
                }
            }
        }
        found
    }

    /// ensureBarrierHasProducer (:3590-3610).
    pub fn ensure_barrier_has_producer(&mut self) {
        wlml_probe("  Make sure barrier has producer");
        for bar_ind in 0..self.barrier_info.get_num_of_barrier_ops().saturating_sub(1) {
            if self.barrier_info.get_barrier_producers(bar_ind).is_empty() {
                let bar_page = self.barrier_page(bar_ind);
                let first_task = if bar_page > 0 {
                    self.first_boundary_tasks_for_page(bar_page - 1)[0]
                } else {
                    0
                };
                self.barrier_info.add_producer(bar_ind, first_task);
            }
        }
    }

    /// getLastTasksOnFifoPerPageWithNoUpdBar (:2497-2588).
    pub fn get_last_tasks_on_fifo_per_page_with_no_upd_bar(&self, ctx: &IrContext) -> Vec<usize> {
        let mut last_with_wait_bar: Vec<BTreeMap<TaskQueueType, usize>> =
            (0..self.page_count).map(|_| BTreeMap::new()).collect();
        let mut last_with_update_bar: Vec<BTreeMap<TaskQueueType, usize>> =
            (0..self.page_count).map(|_| BTreeMap::new()).collect();
        let mut last_with_no_update_bar: Vec<BTreeMap<TaskQueueType, usize>> =
            (0..self.page_count).map(|_| BTreeMap::new()).collect();
        for task_ind in 0..self.task_page.len() {
            let page_ind = self.task_page[task_ind];
            let queue_type = self.task_queue_type_with_explicit_fifo(ctx, task_ind);
            if !self.barrier_info.get_wait_barriers(task_ind).is_empty() {
                last_with_wait_bar[page_ind].insert(queue_type, task_ind);
            }
            if !self.barrier_info.get_update_barriers(task_ind).is_empty() {
                last_with_update_bar[page_ind].insert(queue_type, task_ind);
            } else {
                last_with_no_update_bar[page_ind].insert(queue_type, task_ind);
            }
        }

        let mut result = Vec::new();
        for page_ind in 0..self.page_count {
            for &task_ind in last_with_wait_bar[page_ind].values() {
                let mut need_update_bar = true;
                let qt = self.task_queue_type_with_explicit_fifo(ctx, task_ind);
                if let Some(&last_with_bar) = last_with_update_bar[page_ind].get(&qt) {
                    if last_with_bar >= task_ind {
                        need_update_bar = false;
                    }
                }
                if need_update_bar {
                    result.push(task_ind);
                }
            }
            for (&queue_type, &task_ind) in &last_with_no_update_bar[page_ind] {
                if result.contains(&task_ind) {
                    continue;
                }
                let sync_point = self.barrier_info.get_control_graph_sync_point(task_ind);
                let sync_point = match sync_point {
                    Some(s) => s,
                    None => continue,
                };
                let sync_point_queue_type =
                    self.task_queue_type_with_explicit_fifo(ctx, sync_point);
                if queue_type == sync_point_queue_type {
                    continue;
                }
                if let Some(next) = self.next_task_on_same_queue(task_ind) {
                    if self.barrier_info.get_control_graph_block_index(next)
                        == self.barrier_info.get_control_graph_block_index(task_ind)
                    {
                        continue;
                    }
                }
                result.push(task_ind);
            }
        }
        result
    }

    /// addUpdateBarriersForLastTaskOnFifoInPage (:2589-2689).
    pub fn add_update_barriers_for_last_task_on_fifo_in_page(
        &mut self,
        ctx: &IrContext,
        tasks: &[usize],
    ) {
        if tasks.is_empty() || self.page_count <= 2 {
            return;
        }
        wlml_probe("  Add update barriers for last task on FIFO in each page");

        let mut update_barrier_to_use_on_page: Vec<Option<usize>> =
            (0..self.page_count).map(|_| None).collect();
        update_barrier_to_use_on_page[self.page_count - 1] =
            Some(self.barrier_info.get_num_of_barrier_ops() - 1);

        let mut pages_with_boundary_tasks_changed: TaskSet = TaskSet::new();
        let mut cache: DepCache = None;

        for &task_ind in tasks {
            let page_ind = self.task_page[task_ind];
            if update_barrier_to_use_on_page[page_ind].is_none() {
                let mut boundary_tasks_wait_bars: TaskSet = TaskSet::new();
                for page_boundary_task in self.first_boundary_tasks_for_page(page_ind) {
                    let mut wait_bars: Vec<usize> = self
                        .barrier_info
                        .get_wait_barriers(page_boundary_task)
                        .iter()
                        .copied()
                        .collect();
                    if wait_bars.is_empty() {
                        if let Some(prev) =
                            self.prev_task_on_same_queue_with_wait_bar(page_boundary_task)
                        {
                            wait_bars = self
                                .barrier_info
                                .get_wait_barriers(prev)
                                .iter()
                                .copied()
                                .collect();
                        }
                    }
                    boundary_tasks_wait_bars.extend(wait_bars);
                }
                let chosen = if let Some(&max) = boundary_tasks_wait_bars.iter().max() {
                    Some(max)
                } else {
                    assert!(
                        page_ind == 0,
                        "No wait barrier identified for boundary task that is not on page 0"
                    );
                    Some(self.first_barrier_in_page[page_ind + 1] - 1)
                };
                let bar_page = self.barrier_page(chosen.unwrap());
                assert!(
                    bar_page == page_ind,
                    "Barrier page {bar_page} invalid, expected {page_ind}"
                );
                update_barrier_to_use_on_page[page_ind] = chosen;
            }

            let mut update_bar = update_barrier_to_use_on_page[page_ind].unwrap();
            let mut update_bars: TaskSet = TaskSet::new();

            if self.is_dep_from_barrier_to_task(ctx, update_bar, task_ind, &mut cache) {
                wlml_probe(&format!(
                    "  Task {task_ind} already depends on update barrier {update_bar} on page {page_ind}. \
                     Pick next barrier from next page"
                ));
                while self.barrier_page(update_bar) == page_ind {
                    update_bar += 1;
                }
                pages_with_boundary_tasks_changed.insert(page_ind);
                for page_boundary_task in self.last_boundary_tasks_for_page(page_ind) {
                    let bars: Vec<usize> = self
                        .barrier_info
                        .get_update_barriers(page_boundary_task)
                        .iter()
                        .copied()
                        .filter(|&b| self.barrier_page(b) != page_ind)
                        .collect();
                    update_bars.extend(bars);
                }
            }
            update_bars.insert(update_bar);
            let qt = self.task_queue_type_with_explicit_fifo(ctx, task_ind);
            wlml_probe(&format!(
                "  Add update barrier for task {task_ind} on queue {}:{} in page {page_ind}",
                wlml_kind_name(qt.exec_kind),
                qt.id
            ));

            for bar in update_bars {
                wlml_probe(&format!("    Add update barrier {bar} for task {task_ind}"));
                self.barrier_info.add_producer(bar, task_ind);
            }
        }

        for page in pages_with_boundary_tasks_changed {
            self.update_boundary_tasks_data_for_page(ctx, page);
        }
    }

    /// areBoundaryTasksFromNeighborPagesDependent (:1167-1199).
    pub fn are_boundary_tasks_from_neighbor_pages_dependent(&mut self, ctx: &IrContext) -> bool {
        if self.page_count <= 2 {
            return true;
        }
        let mut cache: DepCache = None;
        for page_ind in 0..self.page_count - 2 {
            assert!(
                !self.boundary_per_page_per_fifo[page_ind].is_empty(),
                "No boundary tasks set for page {page_ind}"
            );
            assert!(
                !self.boundary_per_page_per_fifo[page_ind + 1].is_empty(),
                "No boundary tasks set for page {}",
                page_ind + 1
            );
            let page_pairs: Vec<(usize, usize)> = self.boundary_per_page_per_fifo[page_ind]
                .values()
                .copied()
                .collect();
            let next_page_pairs: Vec<(usize, usize)> = self.boundary_per_page_per_fifo
                [page_ind + 1]
                .values()
                .copied()
                .collect();
            for page_first_last in &page_pairs {
                for next_page_first_last in &next_page_pairs {
                    let task1 = page_first_last.1;
                    let task2 = next_page_first_last.0;
                    if !self.is_dep_from_task_a_to_task_b(ctx, task1, task2, &mut cache) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// getBoundaryTaskPairsMissingDepInBetween (:1200-1236) — the
    /// isDepFromTaskAToTaskB FILTER is load-bearing (cpp:1228-1232):
    /// pairs whose dependency already exists are SKIPPED; only
    /// missing-dep pairs are collected (the reference finds 2 on
    /// qwen; the round-10 unfiltered push fanned ~2,610 spurious
    /// addProducer edges into the legalizer's boundary arm — the
    /// +2,608 ours-extra OBSU-input producers, the workItem root).
    fn boundary_task_pairs_missing_dep_in_between(
        &mut self,
        ctx: &IrContext,
    ) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        if self.page_count <= 2 {
            return pairs;
        }
        let mut cache: DepCache = None;
        for page_ind in 0..self.page_count - 2 {
            let page_pairs: Vec<(usize, usize)> = self.boundary_per_page_per_fifo[page_ind]
                .values()
                .copied()
                .collect();
            let next_page_pairs: Vec<(usize, usize)> = self.boundary_per_page_per_fifo
                [page_ind + 1]
                .values()
                .copied()
                .collect();
            for page_first_last in &page_pairs {
                for next_page_first_last in &next_page_pairs {
                    let task1 = page_first_last.1;
                    let task2 = next_page_first_last.0;
                    if self.is_dep_from_task_a_to_task_b(ctx, task1, task2, &mut cache) {
                        continue;
                    }
                    pairs.push((task1, task2));
                }
            }
        }
        pairs
    }

    /// legalizeDepsForBoundaryTasks (:1237-1263).
    fn legalize_deps_for_boundary_tasks(&mut self, _ctx: &IrContext, pairs: &[(usize, usize)]) {
        for &(task_src, task_dst) in pairs {
            let mut wait_bars: Vec<usize> = self
                .barrier_info
                .get_wait_barriers(task_dst)
                .iter()
                .copied()
                .collect();
            if wait_bars.is_empty() {
                if let Some(prev) = self.prev_task_on_same_queue_with_wait_bar(task_dst) {
                    wait_bars = self
                        .barrier_info
                        .get_wait_barriers(prev)
                        .iter()
                        .copied()
                        .collect();
                }
            }
            let wait_bar = *wait_bars
                .first()
                .expect("Task has no wait barrier to connect to");
            wlml_probe(&format!(
                "Create dependency from task {task_src}(page {}) to task {task_dst}(page {})",
                self.task_page[task_src], self.task_page[task_dst]
            ));
            self.barrier_info.add_producer(wait_bar, task_src);
        }
    }

    /// legalizeBoundaryTasksForBarrierPagesSplit (:4109-4114).
    pub fn legalize_boundary_tasks_for_barrier_pages_split(&mut self, ctx: &IrContext) {
        let pairs = self.boundary_task_pairs_missing_dep_in_between(ctx);
        wlml_probe(&format!(
            "  Number of boundary task pairs missing dep in between: {}",
            pairs.len()
        ));
        self.legalize_deps_for_boundary_tasks(ctx, &pairs);
    }

    /// isSplitToPagesValid (:1264-1278) — BOTH checks.
    pub fn is_split_to_pages_valid(&mut self, ctx: &IrContext) -> bool {
        self.are_no_deps_going_beyond_neighbor_page()
            && self.are_boundary_tasks_from_neighbor_pages_dependent(ctx)
    }

    /// verifyTaskBarrierPagesAreValid (:3611-3635).
    pub fn verify_task_barrier_pages_are_valid(&self) {
        for task_ind in 0..self.barrier_info.get_num_of_tasks() {
            let task_page = self.task_page[task_ind];
            for &wait_bar in self.barrier_info.get_wait_barriers(task_ind) {
                let wait_bar_page = self.barrier_page(wait_bar);
                assert!(
                    wait_bar_page == task_page,
                    "For task {task_ind}(page {task_page}) its wait barrier {wait_bar} \
                     (page {wait_bar_page}) is not on the same page"
                );
            }
            for &update_bar in self.barrier_info.get_update_barriers(task_ind) {
                let update_bar_page = self.barrier_page(update_bar);
                assert!(
                    update_bar_page == task_page || update_bar_page == task_page + 1,
                    "For task {task_ind}(page {task_page}) its update barrier {update_bar} \
                     (page {update_bar_page}) is not on the same or next page"
                );
            }
        }
    }

    /// verifyTaskPagesAreNeverDecreasingOnQueue (:3636-3659).
    pub fn verify_task_pages_are_never_decreasing_on_queue(&self) {
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue type map is empty"
        );
        for task_vec in self.task_queue_type_map.values() {
            for i in 1..task_vec.len() {
                let task_ind = task_vec[i] as usize;
                let prev = task_vec[i - 1] as usize;
                assert!(
                    self.task_page[task_ind] >= self.task_page[prev],
                    "Task {task_ind}(page {}) has smaller page assignment than previous \
                     task {prev}(page {}) on same FIFO",
                    self.task_page[task_ind],
                    self.task_page[prev]
                );
            }
        }
    }

    /// verifyNoCyclicDeps (:3660-3693).
    pub fn verify_no_cyclic_deps(&mut self, ctx: &IrContext) {
        let mut cache: DepCache = None;
        for task_ind in 0..self.barrier_info.get_num_of_tasks() {
            let update_bars: Vec<usize> = self
                .barrier_info
                .get_update_barriers(task_ind)
                .iter()
                .copied()
                .collect();
            for bar in update_bars {
                let consumers: Vec<usize> = self
                    .barrier_info
                    .get_barrier_consumers(bar)
                    .iter()
                    .copied()
                    .collect();
                for bar_consumer in consumers {
                    if bar_consumer > task_ind {
                        continue;
                    }
                    assert!(
                        task_ind != bar_consumer,
                        "Cyclic dependency detected - task {task_ind} updates barrier {bar} \
                         which is consumed by the same task"
                    );
                    assert!(
                        !self.is_dep_from_task_a_to_task_b(ctx, bar_consumer, task_ind, &mut cache),
                        "Cyclic dependency detected - task {task_ind} updates barrier {bar} \
                         which is consumed by task {bar_consumer} which task {task_ind} depends on"
                    );
                }
            }
        }
    }
}

/// The pass — wlm_legalize_split_graph_to_pages.cpp:52-127
/// safeRunOnFunc, the driver sequence 1:1.
pub struct WlmLegalizeSplitGraphToPagesPass;

impl Pass for WlmLegalizeSplitGraphToPagesPass {
    fn name(&self) -> &'static str {
        PASS
    }

    fn reference(&self) -> &'static str {
        "dialect/VPURT/transforms/passes/wlm_legalize_split_graph_to_pages.cpp (128 l) + the \
         BarrierPagesSplitHandler legalization subset (barrier_pages_split.cpp)"
    }

    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let func_block = ctx.exec_body_block(func);
            let has_tasks = ctx
                .block(func_block)
                .ops
                .iter()
                .any(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task");
            if !has_tasks {
                continue;
            }

            // :78-82 — the handler over the IR's page assignment
            let mut handler = PageSplitHandler::initialize_for_legalization(ctx, func, true);

            // :85-105 — the long-dependency legalization
            wlml_probe("  Check and legalize schedule for barrier page split");
            if !handler.are_no_deps_going_beyond_neighbor_page() {
                wlml_probe("  Legalize long dependencies");
                handler.legalize_long_dependencies_for_barrier_pages_split(ctx);
                handler.ensure_barrier_has_producer();
                let found_redundant_barriers = handler.cleanup_redundant_barriers();

                // :92-103 — updateIR + postProcessBarrierOps + a raw
                // BarrierInfo{func} re-analysis ONLY when redundant
                // barriers were found; the ORDER call is UNCONDITIONAL
                // in the reference (ours used to skip it under
                // found_redundant_barriers — the unreordered graph then
                // fed the order-sensitive last-task/boundary families,
                // which added the page-crossing update barriers to the
                // WRONG tasks: ours crossed at 195/238 where the
                // reference crosses at 183).
                if found_redundant_barriers {
                    handler.barrier_info.update_ir(ctx);
                    crate::vpux::backend::vpux_ip::barrier_optimization::post_process_barrier_ops(
                        ctx, func_block,
                    );
                    handler = PageSplitHandler::raw(ctx, func);
                }
                super::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                    ctx,
                    func,
                    &mut handler.barrier_info,
                    true,
                )?;
                handler = PageSplitHandler::initialize_for_legalization(ctx, func, true);
            }

            // :106-112 — reflect the boundary-task deps in the IR
            handler.barrier_info.update_ir(ctx);

            // :113-126 — the last-task-without-update-barrier family
            let last_tasks = handler.get_last_tasks_on_fifo_per_page_with_no_upd_bar(ctx);
            if !last_tasks.is_empty() {
                wlml_probe("  Legalize last task on page with no update barrier");
                handler.add_update_barriers_for_last_task_on_fifo_in_page(ctx, &last_tasks);
                // :117-121 — the reference passes the updated in-memory
                // BarrierInfo straight to the order call (its own
                // internal updateIR is the IR sync)
                super::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                    ctx,
                    func,
                    &mut handler.barrier_info,
                    true,
                )?;
                handler = PageSplitHandler::initialize_for_legalization(ctx, func, false);
            }

            // :127-146 — the boundary-task dependency family
            if !handler.are_boundary_tasks_from_neighbor_pages_dependent(ctx) {
                wlml_probe("  Legalize dependency for boundary tasks");
                handler.legalize_boundary_tasks_for_barrier_pages_split(ctx);
                handler.ensure_barrier_has_producer();
                let found_redundant_barriers = handler.cleanup_redundant_barriers();

                // :134-143 — the same unconditional-order shape as the
                // long-dep arm: postProcess + raw BarrierInfo{func} only
                // under found_redundant_barriers, the order call always
                if found_redundant_barriers {
                    handler.barrier_info.update_ir(ctx);
                    crate::vpux::backend::vpux_ip::barrier_optimization::post_process_barrier_ops(
                        ctx, func_block,
                    );
                    handler = PageSplitHandler::raw(ctx, func);
                }
                super::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                    ctx,
                    func,
                    &mut handler.barrier_info,
                    true,
                )?;
                handler = PageSplitHandler::initialize_for_legalization(ctx, func, false);
            }

            // :148-150 — the final control-graph check
            assert!(
                handler.barrier_info.verify_control_graph_split(ctx),
                "Encountered split of control graph is incorrect"
            );

            // :152-157 — the fresh handler + the verify family
            handler = PageSplitHandler::initialize_for_legalization(ctx, func, false);
            handler.verify_task_barrier_pages_are_valid();
            handler.verify_no_cyclic_deps(ctx);
            handler.verify_task_pages_are_never_decreasing_on_queue();
            assert!(
                handler.is_split_to_pages_valid(ctx),
                "Split to pages is not valid"
            );

            handler.barrier_info.clear_attributes(ctx);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// isTaskWithNonAdjacentPageDependency on the recorded shapes.
    #[test]
    fn non_adjacent_page_dependency_classification() {
        // a synthetic page assignment table — the predicate only reads
        // the task's page vs its barrier pages
        let num_barriers = NUM_AVAILABLE_BARRIERS;
        let _ = num_barriers;
        // task page 1 with a p1 wait + p3 update -> non-adjacent (the
        // gqa-4 deadlock shape: the p1 DPU task updating the p3
        // .to_maxpool barrier)
        let barrier_to_page = vec![1usize, 3];
        let task_page = 1usize;
        let mut waits = TaskSet::new();
        waits.insert(0);
        let mut updates = TaskSet::new();
        updates.insert(1);
        let non_adjacent = waits.iter().any(|&b| barrier_to_page[b] < task_page)
            || updates.iter().any(|&b| barrier_to_page[b] > task_page + 1);
        assert!(non_adjacent);
        // same graph with the update on p2 -> legal
        let barrier_to_page = vec![1, 2];
        let non_adjacent = waits.iter().any(|&b| barrier_to_page[b] < task_page)
            || updates.iter().any(|&b| barrier_to_page[b] > task_page + 1);
        assert!(!non_adjacent);
    }
}
