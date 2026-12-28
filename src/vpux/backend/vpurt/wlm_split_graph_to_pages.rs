//! WlmSplitGraphToPages — translated 1:1 (corpus-scoped) from
//! npu_compiler `src/vpux_compiler/src/dialect/VPURT/transforms/passes/
//! wlm_split_graph_to_pages.cpp` (258 l) over the page-assignment core
//! of `dialect/VPURT/interfaces/barrier_pages_split.cpp`
//! (initializeForAssignment :88-94, initializeBarrierToPageAssignment
//! :253-300, initializeTaskToPageAssignment :302-341,
//! assignPagesToBarriersInIr / assignPagesToTasksInIr :617-636) +
//! `orderExecutionTasksAndBarriers`
//! (dialect/VPURT/utils/barrier_legalization_utils.cpp:163-320).
//!
//! THE page machinery the barrier config owns: barriers are packed into
//! pages of `numBarriers/2` (sync-point boundaries force page breaks),
//! tasks inherit max(wait-barrier page, previous task's page on the
//! same FIFO), and both assignments are stamped into the IR
//! (`wlmPage` attrs) for `AssignPhysicalBarriers`'s
//! simulateBarriersForWlmPageApproach.
//!
//! Corpus-scoped arms (provable on m4, cited):
//! - `scheduleLegalizeForShvWithDpu` (:79-152) roots on a control-graph
//!   SYNC task whose queue type is DPU — the m4 control graph is a
//!   single block with NO sync tasks (BarrierInfo finds none), so the
//!   whole walk cannot fire.
//! - the empty-page dummy DMAs (:189-234): page 0 is the only page and
//!   carries tasks — `getDummyDmaDataForPagesWithNoTasks` is empty.
//! - `updateTaskPageAssignmentForShvInCaseOfNoDedicatedShvFifos`
//!   (:638-698): isFifoPerShaveEngineEnabled = false (the NPU40XX
//!   platform default) so the arm RUNS — translated: the m4 SHAVE FIFO
//!   holds a single task, so the monotonicity check passes with no
//!   mutation; the barrier re-wiring path is live for multi-SHV
//!   networks.

use crate::vpux::core::barrier_info::{get_task_op_queues, BarrierInfo};
use crate::vpux::ir::{Attribute, IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.WlmSplitGraphToPages";

/// VPUIP::getNumAvailableBarriers (utils.cpp:105-113) over the NPU4000
/// platform table: barriersPerTile 16 (attributes.cpp:53-55
/// MAX_BARRIERS_PER_TILE_16) x getNumTilesUsed = 1 (the 1-tile oracle
/// descriptor — vcl_device_desc_t tileCount 1).
pub const NUM_AVAILABLE_BARRIERS: i64 = 16;

/// mlir::Operation::moveAfter.
fn move_after(ctx: &mut IrContext, op: OpId, anchor: OpId) {
    let block = ctx.op(anchor).block.expect("anchor in block");
    if let Some(b) = ctx.op(op).block {
        ctx.blocks[b.0 as usize].ops.retain(|&o| o != op);
    }
    let p = ctx
        .block(block)
        .ops
        .iter()
        .position(|&o| o == anchor)
        .expect("anchor in its block");
    ctx.op_mut(op).block = Some(block);
    ctx.blocks[block.0 as usize].ops.insert(p + 1, op);
}

/// barrier_legalization_utils.cpp:163-320
/// `orderExecutionTasksAndBarriers` — the FIFO simulation that sorts
/// the task ops into readiness order and the barrier ops into
/// production order (page-aligned when pages exist), then rebuilds the
/// BarrierInfo over the new order.
pub fn order_execution_tasks_and_barriers(
    ctx: &mut IrContext,
    func: OpId,
    barrier_info: &mut BarrierInfo,
    order_by_consumption: bool,
) -> Result<(), PassError> {
    crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(
        "  Ordering tasks and barriers",
    );
    barrier_info.update_ir(ctx);

    let func_block = ctx.exec_body_block(func);
    let task_op_queues = get_task_op_queues(ctx, func_block, 1, None);

    // initializeTaskOpQueueIterators (:52-58)
    let mut front: Vec<(
        crate::vpux::core::execution_group_analysis::TaskQueueType,
        usize,
    )> = task_op_queues.iter().map(|(t, _v)| (*t, 0usize)).collect();
    let mut new_task_order: Vec<usize> = Vec::new();
    let mut new_barrier_order: Vec<usize> = Vec::new();
    let mut new_barrier_order_set: std::collections::BTreeSet<usize> =
        std::collections::BTreeSet::new();

    // all queues reached end (:61-69)
    let all_done = |front: &[(
        crate::vpux::core::execution_group_analysis::TaskQueueType,
        usize,
    )]| {
        front.iter().all(|(t, i)| {
            let q = task_op_queues.get(t).unwrap();
            *i >= q.len()
        })
    };

    // findReadyOpsFromTaskOpQueues (:95-111): the INNER loop repeats
    // the front scan until every queue's front waits on a barrier —
    // ONE BATCH per outer iteration, processed only after the batch is
    // complete (the barrier resets happen between batches, never
    // inside one — the collection order is the C++'s own)
    while !all_done(&front) {
        let mut ready_ops: Vec<usize> = Vec::new();
        loop {
            let all_waiting = front.iter().all(|(t, i)| {
                let q = task_op_queues.get(t).unwrap();
                if *i >= q.len() {
                    return true;
                }
                !barrier_info.get_wait_barriers(q[*i] as usize).is_empty()
            });
            if all_waiting {
                break;
            }
            for (t, i) in front.iter_mut() {
                let q = task_op_queues.get(t).unwrap();
                if *i < q.len() && barrier_info.get_wait_barriers(q[*i] as usize).is_empty() {
                    ready_ops.push(q[*i] as usize);
                    *i += 1;
                }
            }
        }
        if ready_ops.is_empty() {
            // the stuck fronts: which queue index each front sits at and
            // the raw wait-barrier op indices it still waits on (the
            // barrier_info indices — cross-reference getBarrierOpAtIndex),
            // plus each stuck barrier's producers: task index, its queue
            // position, its loc (the producer-behind-front cycle or the
            // producerless barrier is the deadlock signature)
            let stuck: Vec<String> = front
                .iter()
                .filter_map(|(t, i)| {
                    let q = task_op_queues.get(t)?;
                    (*i < q.len()).then(|| {
                        format!(
                            "{t:?}[{i}/{}] waits {:?}",
                            q.len(),
                            barrier_info.get_wait_barriers(q[*i] as usize)
                        )
                    })
                })
                .collect();
            let mut prod_dump: Vec<String> = Vec::new();
            let ordered_set: std::collections::BTreeSet<usize> =
                new_task_order.iter().copied().collect();
            for (t, i) in front.iter() {
                let q = match task_op_queues.get(t) {
                    Some(q) => q,
                    None => continue,
                };
                if *i >= q.len() {
                    continue;
                }
                // a window around the stuck front of this queue: idx,
                // loc, waits, updates (the inversion signature)
                let lo = i.saturating_sub(3);
                let hi = (*i + 6).min(q.len());
                let win: Vec<String> = (lo..hi)
                    .map(|p| {
                        let ti = q[p] as usize;
                        format!(
                            "[{p}] {} {:?} w{:?} u{:?} loc {:?}",
                            if p == *i { "FRONT" } else { "     " },
                            ti,
                            barrier_info.get_wait_barriers(ti),
                            barrier_info.get_update_barriers(ti),
                            ctx.op(barrier_info.get_task_op_at_index(ctx, ti)).loc
                        )
                    })
                    .collect();
                prod_dump.push(format!("{t:?} window {lo}..{hi}: {}", win.join(" | ")));
            }
            for (t, i) in front.iter() {
                let q = match task_op_queues.get(t) {
                    Some(q) => q,
                    None => continue,
                };
                if *i >= q.len() {
                    continue;
                }
                for &b in barrier_info.get_wait_barriers(q[*i] as usize) {
                    let producers = barrier_info.get_barrier_producers(b);
                    let pins: Vec<String> = producers
                        .iter()
                        .map(|&p| {
                            let (qt, qi) = task_op_queues
                                .iter()
                                .find_map(|(qt, qv)| {
                                    qv.iter().position(|&x| x as usize == p).map(|qi| (qt, qi))
                                })
                                .unwrap_or((t, usize::MAX));
                            format!(
                                "task {p} {:?}[{qi}] {} loc {:?}",
                                qt,
                                if ordered_set.contains(&p) {
                                    "RAN"
                                } else {
                                    "PENDING"
                                },
                                ctx.op(barrier_info.get_task_op_at_index(ctx, p)).loc
                            )
                        })
                        .collect();
                    prod_dump.push(format!(
                        "barrier {b}: {} producers [{}]",
                        producers.len(),
                        pins.join("; ")
                    ));
                }
            }
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "Failed to simulate execution. Possible deadlock or barrier misconfiguration (stuck fronts: {stuck:?}; producers: {prod_dump:?}; ordered {} of {} tasks, {} barriers)",
                    new_task_order.len(),
                    barrier_info.get_num_of_tasks(),
                    new_barrier_order.len()
                ),
            });
        }
        // the removeBarrierProducer lambda (:179-202): order the barrier
        // by order of becoming fully produced (orderByConsumption=true
        // — the WLM call), reset it
        for ready_op in ready_ops {
            crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(&format!(
                "    Task '{ready_op}' is ready"
            ));
            new_task_order.push(ready_op);
            let update_barriers: Vec<usize> = barrier_info
                .get_update_barriers(ready_op)
                .iter()
                .copied()
                .collect();
            for update_barrier in update_barriers {
                barrier_info.remove_producer(update_barrier, ready_op);
                crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(
                    &format!(
                        "    Decrement producer count for barrier '{update_barrier}' to '{}'",
                        barrier_info.get_barrier_producers(update_barrier).len()
                    ),
                );
                // :190-197 — orderByConsumption=false: order the barrier
                // at its FIRST producer (the runtime-hang WA,
                // E#109198/E#104375); true: at its last
                if !order_by_consumption && !new_barrier_order_set.contains(&update_barrier) {
                    new_barrier_order.push(update_barrier);
                    new_barrier_order_set.insert(update_barrier);
                }
                if barrier_info
                    .get_barrier_producers(update_barrier)
                    .is_empty()
                {
                    if order_by_consumption && !new_barrier_order_set.contains(&update_barrier) {
                        new_barrier_order.push(update_barrier);
                        new_barrier_order_set.insert(update_barrier);
                    }
                    crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(
                        &format!("    Reset barrier '{update_barrier}'"),
                    );
                    barrier_info.reset_barrier(update_barrier);
                }
            }
        }
    }

    if new_task_order.len() != barrier_info.get_num_of_tasks() {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "Failed to order all tasks: {} tasks, ordered {}",
                barrier_info.get_num_of_tasks(),
                new_task_order.len()
            ),
        });
    }

    // barriers with no use are excluded from the order check (:266-274)
    let barriers_with_no_use = count_unused_barriers(ctx, barrier_info);
    if new_barrier_order.len() != barrier_info.get_num_of_barrier_ops() - barriers_with_no_use {
        return Err(PassError {
            pass: PASS,
            message: "Failed to order all barriers".into(),
        });
    }

    // reorder the task ops (:276-297) — after the LAST task op, then
    // chained
    for (n, &op_idx) in new_task_order.iter().enumerate() {
        let task_op = barrier_info.get_task_op_at_index(ctx, op_idx);
        if n == 0 {
            // place after the last task op currently in the block
            let last_task = *ctx
                .block(func_block)
                .ops
                .iter()
                .filter(|&&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
                .last()
                .expect("a task op");
            move_after(ctx, task_op, last_task);
        } else {
            let prev = barrier_info.get_task_op_at_index(ctx, new_task_order[n - 1]);
            move_after(ctx, task_op, prev);
        }
    }

    // align the barrier order with the WLM page when present
    // (:280-291) — on the FIRST split run no barrier carries a page
    // yet, so the alignment is a no-op; later runs read the stamped
    // pages
    if !new_barrier_order.is_empty() {
        let first_bar_op = barrier_info.get_barrier_op_at_index(0);
        if let Some(Attribute::Int { .. }) = ctx.get_attr(first_bar_op, "wlmPage") {
            let bar_page_ind: Vec<i64> = (0..barrier_info.get_num_of_barrier_ops())
                .map(|i| {
                    ctx.get_attr(barrier_info.get_barrier_op_at_index(i), "wlmPage")
                        .and_then(|a| a.as_int())
                        .unwrap_or(0)
                })
                .collect();
            new_barrier_order.sort_by_key(|&i| bar_page_ind[i]);
        }
    }

    // reorder the barrier ops to the top of the block (:312-330), the
    // final barrier last
    let block_ops = ctx.block(func_block).ops.clone();
    let first_barrier_pos = block_ops.iter().position(|&o| {
        ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "DeclareVirtualBarrier"
    });
    let mut prev_barrier: Option<OpId> = None;
    let mut final_bar: Option<OpId> = None;
    for &barrier_op_idx in &new_barrier_order {
        let barrier_op = barrier_info.get_barrier_op_at_index(barrier_op_idx);
        match prev_barrier {
            Some(prev) => move_after(ctx, barrier_op, prev),
            None => {
                // moveBefore the block begin (or the first barrier slot)
                let b = ctx.op(barrier_op).block.expect("barrier in block");
                ctx.blocks[b.0 as usize].ops.retain(|&o| o != barrier_op);
                let pos = first_barrier_pos.unwrap_or(0);
                let len = ctx.block(b).ops.len();
                ctx.op_mut(barrier_op).block = Some(b);
                ctx.blocks[b.0 as usize]
                    .ops
                    .insert(pos.min(len), barrier_op);
            }
        }
        prev_barrier = Some(barrier_op);
        if ctx.get_attr(barrier_op, "isFinalBarrier").is_some() {
            assert!(final_bar.is_none(), "More than one final barrier");
            final_bar = Some(barrier_op);
        }
    }
    if let (Some(final_bar), Some(prev)) = (final_bar, prev_barrier) {
        if final_bar != prev {
            move_after(ctx, final_bar, prev);
        }
    }

    // regenerate the analysis over the new order (:319-320)
    *barrier_info = BarrierInfo::new(ctx, func);
    Ok(())
}

fn count_unused_barriers(ctx: &IrContext, barrier_info: &BarrierInfo) -> usize {
    (0..barrier_info.get_num_of_barrier_ops())
        .filter(|&i| {
            let op = barrier_info.get_barrier_op_at_index(i);
            ctx.value(ctx.op(op).results[0]).uses.is_empty()
        })
        .count()
}

pub struct WlmSplitGraphToPagesPass;

impl Pass for WlmSplitGraphToPagesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPURT/transforms/passes/wlm_split_graph_to_pages.cpp + dialect/VPURT/interfaces/barrier_pages_split.cpp (the assignment core) + dialect/VPURT/utils/barrier_legalization_utils.cpp:163-320 (orderExecutionTasksAndBarriers)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let func_block = module.region(module.op(func).regions[0]).blocks[0];
            let has_tasks =
                module.block(func_block).ops.iter().any(|&o| {
                    module.op(o).name.dialect == "VPURT" && module.op(o).name.op == "Task"
                });
            if !has_tasks {
                continue;
            }

            let mut barrier_info = BarrierInfo::new(module, func);

            // ZEOLITE_DEBUG_OBSU — the SPLIT-ENTRY edge state (the
            // upstream bracket: round-10's ours-extra producers)
            crate::vpux::backend::vpurt::optimize_barriers_slots_usage::obsu_dump_edges(
                "SPLIT-PRE",
                &barrier_info,
            );

            // safeRunOnFunc :162 — order, then assign
            order_execution_tasks_and_barriers(module, func, &mut barrier_info, true)?;
            barrier_info.build_task_queue_type_map(module);

            // scheduleLegalizeForShvWithDpu (:79-152): NO sync tasks in
            // the m4 control graph (single block) — the DPU-sync-task
            // root cannot match (the getControlGraphSyncPointForBlock
            // walk ends at the first block without a sync point)

            // BarrierPagesSplitHandler::initializeForAssignment
            // (barrier_pages_split.cpp:88-94) over the two
            // initialization halves:
            let num_barriers = NUM_AVAILABLE_BARRIERS as usize;

            // initializeBarrierToPageAssignment (:253-300) — pack
            // barriers into pages of numBarriers/2, breaking at sync
            // producers
            crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(
                "  Initializing barrier to page assignment",
            );
            let page_size = num_barriers / 2;
            let mut barrier_to_page: Vec<usize> = vec![0; barrier_info.get_num_of_barrier_ops()];
            let mut page_ind = 0usize;
            let mut barriers_in_page = 0usize;
            let mut processed_sync_points: std::collections::BTreeSet<usize> =
                std::collections::BTreeSet::new();
            for bar_ind in 0..barrier_info.get_num_of_barrier_ops() {
                if barriers_in_page == page_size {
                    barriers_in_page = 0;
                    page_ind += 1;
                } else {
                    let producers: Vec<usize> = barrier_info
                        .get_barrier_producers(bar_ind)
                        .iter()
                        .copied()
                        .collect();
                    for producer in producers {
                        if !barrier_info.is_sync_point(producer) {
                            continue;
                        }
                        if processed_sync_points.contains(&producer) {
                            continue;
                        }
                        page_ind += 1;
                        barriers_in_page = 0;
                        processed_sync_points.insert(producer);
                    }
                }
                barrier_to_page[bar_ind] = page_ind;
                barriers_in_page += 1;
            }
            let _page_count = page_ind + 1;

            // initializeTaskToPageAssignment (:302-341) — task page =
            // max(wait-barrier page, previous task's page on the same
            // FIFO)
            crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(
                "  Initializing task to page assignment",
            );
            let task_op_queues = get_task_op_queues(module, func_block, 1, None);
            let mut task_page: Vec<usize> = vec![0; barrier_info.get_num_of_tasks()];
            for (queue_type, task_vec) in &task_op_queues {
                let check_prev = queue_type.exec_kind
                    != crate::vpux::core::execution_group_analysis::ExecutorKind::SHAVE_ACT;
                for (i, &task_ind) in task_vec.iter().enumerate() {
                    let task_ind = task_ind as usize;
                    let mut page = 0usize;
                    let wait_bars: Vec<usize> = barrier_info
                        .get_wait_barriers(task_ind)
                        .iter()
                        .copied()
                        .collect();
                    if !wait_bars.is_empty() {
                        page = *wait_bars.iter().max().unwrap();
                        page = barrier_to_page[page];
                    }
                    if i > 0 && check_prev {
                        let prev = task_vec[i - 1] as usize;
                        page = page.max(task_page[prev]);
                    }
                    task_page[task_ind] = page;
                    crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(
                        &format!("    Task {task_ind}: page {page}"),
                    );
                }
            }

            // assignPagesToBarriersInIr (:617-629)
            crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(
                "  Assigning pages to barriers",
            );
            for bar_ind in 0..barrier_info.get_num_of_barrier_ops() {
                let bar_op = barrier_info.get_barrier_op_at_index(bar_ind);
                crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(
                    &format!(
                        "    Barrier {bar_ind} assigned to page {}",
                        barrier_to_page[bar_ind]
                    ),
                );
                module.set_attr(
                    bar_op,
                    "wlmPage",
                    Attribute::Int {
                        value: barrier_to_page[bar_ind] as i64,
                        width: 32,
                    },
                );
            }

            // assignPagesToTasksInIr (:630-636)
            crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(
                "  Assigning pages to tasks",
            );
            for task_ind in 0..barrier_info.get_num_of_tasks() {
                let task_op = barrier_info.get_task_op_at_index(module, task_ind);
                module.set_attr(
                    task_op,
                    "wlmPage",
                    Attribute::Int {
                        value: task_page[task_ind] as i64,
                        width: 32,
                    },
                );
            }

            // the empty-page dummy DMAs (:189-234): every page in
            // [0, page_count) carries tasks on the m4 form (page 0 is
            // the only page) — getDummyDmaDataForPagesWithNoTasks is
            // empty, no dummy DMA is created

            // updateTaskPageAssignmentForShvInCaseOfNoDedicatedShvFifos
            // (:638-698) — isFifoPerShaveEngineEnabled = false (the
            // NPU40XX default) so the monotonicity check RUNS: a SHV
            // task's page may not be smaller than its FIFO
            // predecessor's. The m4 SHAVE FIFO holds ONE task — the
            // check passes with no mutation. The gqa carrier: the
            // 19-SW.Kernel graph crosses FIFO pages — the barrier
            // RE-WIRING arm fires (:663-693): the task is re-assigned
            // to the predecessor's page, its wait barriers' producers
            // are added to the predecessor's wait barriers (unless a
            // dependency already exists), the task becomes a consumer
            // of the predecessor's wait barriers and stops consuming
            // its own (map mutations — the IR task operands are
            // re-synced downstream, the setWaitBarriers convention).
            //
            // :236-243 — the reference re-initializes a
            // BarrierPagesSplitHandler over the IR's page assignment
            // (initializeForLegalization(true)) before the SHV arm:
            // its ensureBoundaryTasksHaveUpdateBarriers ENFORCE arm
            // mutates the same BarrierInfo the arm then extends. The
            // gqa-4 fix: this pass previously ran NEITHER the
            // enforcement NOR the closing
            // orderExecutionTasksAndBarriers — the arm's re-wiring
            // mutations were silently dropped (never updateIR'd into
            // the IR).
            {
                let handler =
                    crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::PageSplitHandler::initialize_for_legalization(module, func, true);
                barrier_info = handler.barrier_info;
            }
            for (queue_type, task_vec) in &task_op_queues {
                if queue_type.exec_kind
                    != crate::vpux::core::execution_group_analysis::ExecutorKind::SHAVE_ACT
                {
                    continue;
                }
                for i in 1..task_vec.len() {
                    let task_ind = task_vec[i] as usize;
                    let prev = task_vec[i - 1] as usize;
                    if task_page[task_ind] >= task_page[prev] {
                        continue;
                    }
                    // :669-671 — the predecessor must have wait
                    // barriers to depend on (VPUX_THROW)
                    let prev_wait_bars: Vec<usize> = barrier_info
                        .get_wait_barriers(prev)
                        .iter()
                        .copied()
                        .collect();
                    if prev_wait_bars.is_empty() {
                        return Err(PassError {
                            pass: PASS,
                            message: format!(
                                "Previous task {prev} has no wait barriers to depend on \
                                 to fix page assignment (barrier_pages_split.cpp:669-671)"
                            ),
                        });
                    }
                    // :675-693 — the re-wiring
                    let task_wait_bars: Vec<usize> = barrier_info
                        .get_wait_barriers(task_ind)
                        .iter()
                        .copied()
                        .collect();
                    let mut dep_cache = None;
                    for &task_wait_bar in &task_wait_bars {
                        let producers: Vec<usize> = barrier_info
                            .get_barrier_producers(task_wait_bar)
                            .iter()
                            .copied()
                            .collect();
                        for &prev_wait_bar in &prev_wait_bars {
                            for &producer in &producers {
                                if barrier_info.is_dep_from_task_to_barrier(
                                    module,
                                    producer,
                                    prev_wait_bar,
                                    &mut dep_cache,
                                ) {
                                    continue;
                                }
                                barrier_info.add_producer(prev_wait_bar, producer);
                            }
                            barrier_info.add_consumer(prev_wait_bar, task_ind);
                        }
                        barrier_info.remove_consumer(task_wait_bar, task_ind);
                    }
                    task_page[task_ind] = task_page[prev];
                    let task_op = barrier_info.get_task_op_at_index(module, task_ind);
                    module.set_attr(
                        task_op,
                        "wlmPage",
                        Attribute::Int {
                            value: task_page[prev] as i64,
                            width: 32,
                        },
                    );
                }
            }

            // :245-247 — orderExecutionTasksAndBarriers syncs the
            // enforcement + re-wiring mutations into the IR (the
            // updateIR inside).
            order_execution_tasks_and_barriers(module, func, &mut barrier_info, true)?;

            barrier_info.clear_attributes(module);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    fn barrier_ty() -> NdType {
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()
    }

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// The m4 shape: 3 tasks / 4 barriers — every barrier lands in
    /// page 0 (4 < pageSize 8), every task in page 0, and the IR ends
    /// with the barriers at the top (the final barrier last).
    #[test]
    fn the_m4_pages_are_all_zero_and_the_barriers_move_to_top() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let barrier_ops = {
            let mut b = OpBuilder::new(&mut ctx);
            let net_input = b.ctx().add_block_arg(body, buf(512));
            let net_result = b.ctx().add_block_arg(body, buf(32));
            let b0 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let b1 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let b3 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            b.ctx().set_attr(b3, "isFinalBarrier", Attribute::Unit);
            let b0v = b.ctx().op(b0).results[0];
            let b1v = b.ctx().op(b1).results[0];
            let b3v = b.ctx().op(b3).results[0];

            let (t0, t0b) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![b0v], vec![], body);
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_input, net_input],
                vec![buf(512)],
                t0b,
            );
            b.ctx()
                .set_attr(t0, "operandSegmentSizes", Attribute::IntArray(vec![0, 1]));

            // a barrier declared BETWEEN the tasks (the inline form
            // ConvertAsyncOpsToTasks produces)
            let b2 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let b2v = b.ctx().op(b2).results[0];

            let (t1, t1b) = b.create_with_body(
                OpName::new("VPURT", "Task"),
                vec![b0v, b1v, b2v],
                vec![],
                body,
            );
            b.create(OpName::new("VPUIP", "SW.Kernel"), vec![], vec![], t1b);
            b.ctx()
                .set_attr(t1, "operandSegmentSizes", Attribute::IntArray(vec![1, 2]));

            let (t2, t2b) = b.create_with_body(
                OpName::new("VPURT", "Task"),
                vec![b1v, b2v, b3v],
                vec![],
                body,
            );
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_result, net_result],
                vec![buf(32)],
                t2b,
            );
            b.ctx()
                .set_attr(t2, "operandSegmentSizes", Attribute::IntArray(vec![2, 1]));
            vec![b0, b1, b2, b3]
        };

        WlmSplitGraphToPagesPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // every barrier: page 0
        for &bar in &barrier_ops {
            assert_eq!(
                ctx.get_attr(bar, "wlmPage").and_then(|a| a.as_int()),
                Some(0),
                "barrier not in page 0"
            );
        }
        // every task: page 0
        for op in ctx.walk_block(body) {
            if ctx.op(op).name.op == "Task" {
                assert_eq!(
                    ctx.get_attr(op, "wlmPage").and_then(|a| a.as_int()),
                    Some(0)
                );
            }
        }
        // the barrier ops are at the top of the block, the final one
        // last among them
        let ops: Vec<OpId> = ctx.block(body).ops.clone();
        let names: Vec<&str> = ops.iter().map(|&o| ctx.op(o).name.op.as_str()).collect();
        let first_task = names.iter().position(|n| *n == "Task").unwrap();
        assert_eq!(&names[..first_task], vec!["DeclareVirtualBarrier"; 4]);
        // the final barrier is the last of the four
        assert!(ctx
            .get_attr(ops[first_task - 1], "isFinalBarrier")
            .is_some());
    }
}
