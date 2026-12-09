//! FindWlmEnqueueBarrierWithPages — translated 1:1 from npu_compiler
//! `src/vpux_compiler/src/dialect/VPURT/transforms/passes/
//! find_wlm_enqueue_barrier_with_pages.cpp` (84 l) over the
//! BarrierPagesSplitHandler enqueue core
//! (`dialect/VPURT/interfaces/barrier_pages_split.cpp`):
//! `initializeForEnqueue` (:202-221) + `initializePageSplitData`
//! (:96-110) + `initializeBoundaryTasksData` (:500-557) +
//! `updateBoundaryTasksDataForTask` (:374-410) +
//! `getLastBoundaryTasksForPage` (:599-615) +
//! `getTaskQueueTypeWithExplicitFifo` (:358-372) and
//! `getAndLegalizeEnqueueBarrierData` (:3479-3563) — the FULL
//! multi-page form (the zdec11 session; the wave-11 translation was
//! the single-page corpus scope).
//!
//! THE ENQUEUE MODEL (the reference's own block comment, :3454-3477):
//! - Page0 DMAs and non-boundary DMAs in Page1 - enqueue at BOOTSTRAP
//! - Page0 DPUs/SHVs and non-boundary DPUs/SHVs in Page1 - at the
//!   start barrier
//! - Boundary tasks in Page1 - at the Page0 enqueue barrier
//! - Non-boundary tasks in PageN (N>=2) - at the PageN-2 enqueue
//!   barrier
//! - Boundary tasks in PageN (N>=2) - at the PageN-1 enqueue barrier
//!
//! Each page's enqueue barrier (`enqBarrierPerPageVec`) is the FIRST
//! barrier of page N-2 (page 2's is bumped past the start barrier,
//! :3490-3500), LEGALIZED to also be consumed by page N-2's boundary
//! tasks (addConsumer :3503-3510 — the extra wait words the final DMA
//! descriptors carry).
//!
//! Corpus-scoped gaps (loud, cited): `findShvSubmitSyncDmaTasks`
//! (:171-199), `findShvTasksWithDpuOrDma` (:127-169) and
//! `initPrevPhysBarrierData` feed only the FWLM_V1 skip-DMA machinery
//! and the WlmLegalize page>=2 arms — no SkipDMA op exists on this
//! corpus (tree-r6 8_23: zero SkipDMAs) and the legalize pass owns
//! those maps; every member is cited at its use site there.
//!
//! Substrate representation: the reference's TaskOp carries the
//! enqueue barrier as a dedicated operand slot (AttrSizedOperand
//! Segments' third segment) that does NOT count as a barrier consumer
//! or producer. This substrate records it as the `enqueueBarrier`
//! Int attr (the ConfigureBarrier op id) — same information, no
//! operand-segment churn in the barrier analyses; the serialization
//! (elf_out) resolves it. Recorded judgment, byte gate arbitrates.

use crate::vpux::core::barrier_info::{get_executor_kind, BarrierInfo};
use crate::vpux::core::execution_group_analysis::ExecutorKind;
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.FindWlmEnqueueBarrierWithPages";

pub struct FindWlmEnqueueBarrierWithPagesPass;

impl Pass for FindWlmEnqueueBarrierWithPagesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPURT/transforms/passes/find_wlm_enqueue_barrier_with_pages.cpp + barrier_pages_split.cpp:202-221/3479-3563 (the enqueue core, corpus-scoped)"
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
            barrier_info.build_task_queue_type_map(module);

            // initializeForEnqueue (:202-221). The
            // findShvSubmitSyncDmaTasks/findShvTasksWithDpuOrDma/
            // initPrevPhysBarrierData members are recorded gaps (the
            // module doc) — the enqueue core reads none of them.

            // initializePageSplitData (:96-110) — the page count from
            // the LAST barrier's wlmPage stamp, the assignments read
            // back from the IR (readTaskPageAssignmentFromIr
            // :302-317 / readBarrierPageAssignmentFromIr :227-252).
            let num_barriers = barrier_info.get_num_of_barrier_ops();
            let last_bar_op = barrier_info.get_barrier_op_at_index(num_barriers - 1);
            let page_count = module
                .get_attr(last_bar_op, "wlmPage")
                .and_then(|a| a.as_int())
                .map(|p| p as usize + 1)
                .ok_or_else(|| PassError {
                    pass: PASS,
                    message: format!(
                        "Barrier {last_bar_op:?} does not have page assignment \
                          (initializePageSplitData — barrier_pages_split.cpp:101-104)"
                    ),
                })?;
            let barrier_to_page: Vec<usize> = (0..num_barriers)
                .map(|b| {
                    let bar_op = barrier_info.get_barrier_op_at_index(b);
                    module
                        .get_attr(bar_op, "wlmPage")
                        .and_then(|a| a.as_int())
                        .map(|p| p as usize)
                        .ok_or_else(|| PassError {
                            pass: PASS,
                            message: format!(
                                "Barrier {bar_op:?} does not have page assignment \
                                  (readBarrierPageAssignmentFromIr :234-238)"
                            ),
                        })
                })
                .collect::<Result<_, _>>()?;
            let mut first_barrier_in_page: Vec<usize> = vec![0; page_count];
            for (b, &p) in barrier_to_page.iter().enumerate() {
                if p > 0 && first_barrier_in_page[p] == 0 {
                    first_barrier_in_page[p] = b;
                }
            }
            let num_tasks = barrier_info.get_num_of_tasks();
            let task_to_page: Vec<usize> = (0..num_tasks)
                .map(|t| {
                    let task_op = barrier_info.get_task_op_at_index(module, t);
                    module
                        .get_attr(task_op, "wlmPage")
                        .and_then(|a| a.as_int())
                        .map(|p| p as usize)
                        .unwrap_or(0)
                })
                .collect();

            // initializeBoundaryTasksData (:503-516) +
            // updateBoundaryTasksDataForTask (:374-410) — per (page,
            // explicit FIFO) the first task whose update barriers
            // leave the page, then every later task on that FIFO
            // extends `last`. getTaskQueueTypeWithExplicitFifo
            // (:358-372) over the handler's own getTaskQueueType
            // (:345-352): the BarrierInfo MAP lookup first, and when
            // the queue is not initialized there (UNKNOWN — the map
            // omits SHAVE_ACT when fifo-per-shave-engine is off, the
            // NPU40XX config) the DIRECT op query
            // (VPURT::getTaskQueueType(taskOp, false), task.cpp:
            // 83-121). With the direct result SHAVE_ACT and fifo
            // disabled, the FAKE per-task id fires — every SHV task
            // is its own FIFO (the zdec18 root: our map lookup
            // returned (UNKNOWN, 0) for every SHV task with no
            // fallback, collapsing softmax_intile_0/1 onto one queue
            // and keeping only intile_1 as the page's boundary task —
            // intile_0 lost the enqueue-barrier wait, the
            // managedBarrier consumer count 3 vs 4 on entries 8/23).
            // GQA RECONCILE (zdec18): additive — the fallback only
            // changes SHV tasks the map does not know.
            let fifo_per_shave_engine = false;
            let handler_queue_type =
                |t: usize,
                 barrier_info: &BarrierInfo|
                 -> crate::vpux::core::barrier_info::TaskQueueType {
                    let q = barrier_info.get_task_queue_type(t);
                    if barrier_info.is_task_queue_type_initialized(q) {
                        return q;
                    }
                    let task_op = barrier_info.get_task_op_at_index(module, t);
                    crate::vpux::core::barrier_info::get_task_queue_type(
                        module,
                        task_op,
                        false,
                        barrier_info.queue_config.num_tiles,
                    )
                };
            let explicit_fifo = |t: usize| {
                let q = handler_queue_type(t, &barrier_info);
                if fifo_per_shave_engine || q.exec_kind != ExecutorKind::SHAVE_ACT {
                    q
                } else {
                    crate::vpux::core::barrier_info::TaskQueueType::new(q.exec_kind, t as i64)
                }
            };
            let mut first_and_last_boundary: Vec<
                std::collections::BTreeMap<
                    crate::vpux::core::barrier_info::TaskQueueType,
                    (usize, usize),
                >,
            > = vec![std::collections::BTreeMap::new(); page_count];
            for t in 0..num_tasks {
                let task_page = task_to_page[t];
                let queue = explicit_fifo(t);
                let wait_bars = barrier_info.get_wait_barriers(t).clone();
                let update_bars = barrier_info.get_update_barriers(t).clone();
                if wait_bars.is_empty() && update_bars.is_empty() {
                    // :379-383 — no page affiliation
                    continue;
                }
                match first_and_last_boundary[task_page].entry(queue) {
                    std::collections::btree_map::Entry::Vacant(v) => {
                        // :386-395 — all update barriers in the page:
                        // not a boundary task
                        if update_bars.iter().all(|&b| barrier_to_page[b] == task_page) {
                            continue;
                        }
                        v.insert((t, t));
                    }
                    std::collections::btree_map::Entry::Occupied(mut e) => {
                        if t < e.get().1 {
                            continue;
                        }
                        e.get_mut().1 = t;
                    }
                }
            }
            // getLastBoundaryTasksForPage (:599-615) — the `last`
            // member of each FIFO, sorted
            let last_boundary_tasks = |page: usize| -> Vec<usize> {
                let mut v: Vec<usize> = first_and_last_boundary[page]
                    .values()
                    .map(|&(_, last)| last)
                    .collect();
                v.sort_unstable();
                v
            };
            if std::env::var("ZDEC18_FWLM_DEBUG").is_ok() {
                for p in 0..page_count {
                    eprintln!(
                        "ZDEC18 page {p}: last_boundary={:?}",
                        last_boundary_tasks(p)
                    );
                }
            }
            // the isBoundaryTask test (:3531-3539) — any update
            // barrier in a later page
            let boundary_task_flags: Vec<bool> = (0..num_tasks)
                .map(|t| {
                    let task_page = task_to_page[t];
                    barrier_info
                        .get_update_barriers(t)
                        .iter()
                        .any(|&b| barrier_to_page[b] > task_page)
                })
                .collect();

            // Locate the start barrier (:214-220).
            let mut start_barrier_op: Option<OpId> = None;
            for bar_ind in 0..barrier_info.get_num_of_barrier_ops() {
                let bar_op = barrier_info.get_barrier_op_at_index(bar_ind);
                if module.get_attr(bar_op, "isStartBarrier").is_some() {
                    start_barrier_op = Some(bar_op);
                    break;
                }
            }
            let start_barrier_op = start_barrier_op.ok_or_else(|| PassError {
                pass: PASS,
                message: "Start barrier index is not set (initializeForEnqueue — \
                          barrier_pages_split.cpp:214-220)"
                    .into(),
            })?;
            let start_barrier_idx =
                barrier_info.get_index_of_barrier(module, start_barrier_op) as usize;

            // getAndLegalizeEnqueueBarrierData (:3484-3511) — the
            // per-page enqueue barriers + the boundary-task consumer
            // legalization.
            let mut enq_barrier_per_page: Vec<usize> = Vec::with_capacity(page_count);
            for page_ind in 2..page_count {
                // Tasks which use barriers from PageN to be enqueued
                // at a barrier from PageN-2 (:3487-3488)
                let mut bar_ind = first_barrier_in_page[page_ind - 2];
                if page_ind == 2 && bar_ind == start_barrier_idx {
                    // :3490-3500 — the start barrier is Page0/Page1's
                    // DPU+SHV enqueue target; Page2 must take the next
                    // one
                    bar_ind += 1;
                    if barrier_to_page[bar_ind] != 0 {
                        return Err(PassError {
                            pass: PASS,
                            message: "No available barrier to be used as enqueue \
                                      barrier for Page 2 tasks (:3497-3499)"
                                .into(),
                        });
                    }
                }
                enq_barrier_per_page.push(bar_ind);
                // :3502-3510 — the boundary tasks of PageN-2 also
                // CONSUME the enqueue barrier (the legalized extra
                // waits; barrierInfo.updateIR materializes them)
                for &boundary_task in &last_boundary_tasks(page_ind - 2) {
                    barrier_info.add_consumer(bar_ind, boundary_task);
                }
            }

            // the per-task assignment (:3513-3557) — task-index order
            // (the reference's taskInd loop), the queue lookup via the
            // analysis map
            //
            // ZEOLITE_DEBUG_ENQ — the round-8 workItem attribution
            // probe (read-only): the per-task decision trace in the
            // reference's own LOG_TRACE form + the per-page enqueue
            // barriers (diffed vs q8-ref-enq.log)
            let debug_enq = std::env::var("ZEOLITE_DEBUG_ENQ").is_ok();
            if debug_enq {
                eprintln!(
                    "ENQ-PROBE start barrier {start_barrier_idx} pages {page_count} enq_per_page {:?} first_in_page {:?}",
                    enq_barrier_per_page, first_barrier_in_page
                );
            }
            let mut prev_enq_per_queue: std::collections::BTreeMap<
                crate::vpux::core::barrier_info::TaskQueueType,
                Option<usize>,
            > = std::collections::BTreeMap::new();
            let mut enqueue_barrier_per_task: Vec<Option<usize>> = Vec::with_capacity(num_tasks);
            for task_ind in 0..num_tasks {
                let task_op = barrier_info.get_task_op_at_index(module, task_ind);
                // :3511 — the handler's getTaskQueueType (:344-352): the
                // BarrierInfo MAP lookup FIRST, and when the map does not
                // know the queue (SHAVE_ACT with fifo-per-engine off, or
                // the list-1 marshalling DMA) the DIRECT op query
                // (VPURT::getTaskQueueType(taskOp, false), task.cpp:83-121).
                // The raw map lookup mis-classifies those as UNKNOWN:0 —
                // a list-1 task then takes the START barrier instead of
                // BOOTSTRAP (the round-8 -1 DMA/list-1 work item) and the
                // prev-task-on-queue adjustment keys collapse SHV chains.
                let queue_type = handler_queue_type(task_ind, &barrier_info);
                let task_page = task_to_page[task_ind];

                let mut enq_bar =
                    if task_page == 0 || (task_page == 1 && !boundary_task_flags[task_ind]) {
                        // :3521-3531 — Page 0 / Page 1 non-boundary:
                        // bootstrap for DMA, the start barrier otherwise
                        // (the reference tests the QUEUE type here, :3526)
                        if queue_type.exec_kind == ExecutorKind::DMA_NN {
                            None
                        } else {
                            Some(start_barrier_idx)
                        }
                    } else if boundary_task_flags[task_ind] {
                        // :3534-3538 — boundary: the previous page's
                        // enqueue barrier
                        Some(enq_barrier_per_page[task_page - 1])
                    } else {
                        // :3540-3543 — non-boundary: two pages before
                        Some(enq_barrier_per_page[task_page - 2])
                    };

                // the prev-task-on-queue monotonic rule (:3546-3557)
                if let Some(Some(prev)) = prev_enq_per_queue.get(&queue_type) {
                    match enq_bar {
                        Some(cur) if cur < *prev => {
                            enq_bar = Some(*prev);
                            if debug_enq {
                                eprintln!(
                                    "ENQ-PROBE task {task_ind}(page {task_page}) q {:?} boundary {} ADJUST {:?}",
                                    queue_type, boundary_task_flags[task_ind], enq_bar
                                );
                            }
                        }
                        None => {
                            enq_bar = Some(*prev);
                            if debug_enq {
                                eprintln!(
                                    "ENQ-PROBE task {task_ind}(page {task_page}) q {:?} boundary {} SET-PREV {prev}",
                                    queue_type, boundary_task_flags[task_ind]
                                );
                            }
                        }
                        _ => {}
                    }
                }
                if debug_enq {
                    let u_pages: Vec<(usize, usize)> = barrier_info
                        .get_update_barriers(task_ind)
                        .iter()
                        .map(|&b| (b, barrier_to_page[b]))
                        .collect();
                    let w_pages: Vec<(usize, usize)> = barrier_info
                        .get_wait_barriers(task_ind)
                        .iter()
                        .map(|&b| (b, barrier_to_page[b]))
                        .collect();
                    let tu = barrier_info.get_task_op_at_index(module, task_ind);
                    let inner = {
                        let body = module.exec_body_block(tu);
                        module.block(body).ops.first().copied()
                    };
                    eprintln!(
                        "ENQ-PROBE task {task_ind}(page {task_page}) q {:?} boundary {} enq {:?} u_pages {u_pages:?} w_pages {w_pages:?} inner {:?} loc {:?}",
                        queue_type,
                        boundary_task_flags[task_ind],
                        enq_bar,
                        inner.map(|o| module.op(o).name.clone()),
                        module.op(tu).loc
                    );
                }
                prev_enq_per_queue.insert(queue_type, enq_bar);
                enqueue_barrier_per_task.push(enq_bar);
            }

            // barrierInfo.updateIR() (:57-58 of the pass driver) — the
            // legalized consumers become real wait operands
            barrier_info.update_ir(module);

            // the assignment (:64-71): taskOp.getEnqueueBarrierMutable
            // ().assign(enqBar) — only for tasks WITH a barrier
            for (task_ind, enq) in enqueue_barrier_per_task.iter().enumerate() {
                if let Some(bar_idx) = enq {
                    let bar_op = barrier_info.get_barrier_op_at_index(*bar_idx);
                    module.set_attr(
                        barrier_info.get_task_op_at_index(module, task_ind),
                        crate::vpux::backend::vpurt::TASK_ENQUEUE_BARRIER,
                        crate::vpux::ir::Attribute::Int {
                            value: bar_op.0 as i64,
                            width: 32,
                        },
                    );
                }
            }

            // clearAttributes (:74)
            barrier_info.clear_attributes(module);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type;
    use crate::vpux::core::barrier_info::build_task_op;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};
    use crate::vpux::passes::PassContext;

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// The m4-shaped single-page form: the start barrier + 3 DMA tasks
    /// + 1 SHAVE task — the kernel gets the start barrier as its
    /// enqueue barrier, the DMAs get none (bootstrap).
    #[test]
    fn the_kernel_enqueues_at_the_start_barrier() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (start_op, kernel_task) = {
            let mut b = OpBuilder::new(&mut ctx);
            let net_input = b.ctx().add_block_arg(body, buf(512));
            let start_op = b.create(
                OpName::new("VPURT", "ConfigureBarrier"),
                vec![],
                vec![placeholder_barrier_type()],
                body,
            );
            b.ctx()
                .set_attr(start_op, "isStartBarrier", Attribute::Unit);
            b.ctx().set_attr(
                start_op,
                "wlmPage",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            b.ctx().set_attr(
                start_op,
                "id",
                Attribute::Int {
                    value: 3,
                    width: 32,
                },
            );
            let in_op = b.create(
                OpName::new("VPURT", "ConfigureBarrier"),
                vec![],
                vec![placeholder_barrier_type()],
                body,
            );
            b.ctx().set_attr(
                in_op,
                "wlmPage",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            b.ctx().set_attr(
                in_op,
                "id",
                Attribute::Int {
                    value: 2,
                    width: 32,
                },
            );
            let start_val = b.ctx().op(start_op).results[0];
            let in_val = b.ctx().op(in_op).results[0];

            // 3 DMA tasks: the start SyncDMA, the input copy, the result
            let t0 = build_task_op(b.ctx(), body, "NNDMA", vec![], vec![start_val]);
            let t1 = build_task_op(b.ctx(), body, "NNDMA", vec![start_val], vec![in_val]);
            let t2 = build_task_op(b.ctx(), body, "NNDMA", vec![in_val], vec![]);
            let _ = (t0, t2, net_input);

            // the kernel task: waits the input barrier
            let kernel = build_task_op(b.ctx(), body, "SW.Kernel", vec![in_val], vec![]);
            (start_op, kernel)
        };

        FindWlmEnqueueBarrierWithPagesPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // the kernel carries the START barrier as its enqueue barrier
        let enq = ctx
            .get_attr(
                kernel_task,
                crate::vpux::backend::vpurt::TASK_ENQUEUE_BARRIER,
            )
            .and_then(|a| a.as_int())
            .expect("the kernel has an enqueue barrier");
        assert_eq!(enq as u32, start_op.0);
        // the start barrier's consumer count is UNCHANGED (the enqueue
        // consumption is not a descriptor wait): still exactly the
        // input-copy task
        let start_val = ctx.op(start_op).results[0];
        let consumers = ctx
            .users(start_val)
            .into_iter()
            .filter(|&u| {
                let seg = ctx
                    .get_attr(u, "operandSegmentSizes")
                    .and_then(|a| a.as_int_array())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                if seg.is_empty() {
                    return false;
                }
                let ops = ctx.op(u).operands.clone();
                ops[..seg[0] as usize].contains(&start_val)
            })
            .count();
        assert_eq!(consumers, 1, "the enqueue consumption is not a wait");
    }
}
