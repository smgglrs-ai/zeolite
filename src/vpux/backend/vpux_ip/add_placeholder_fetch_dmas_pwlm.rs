//! AddPlaceholderFetchDMAsPWLM — translated 1:1, corpus-scoped
//! (dialect/VPUIP/transforms/passes/add_placeholder_fetch_dmas_pwlm.cpp,
//! 481 l).
//!
//! THE WAVE-12 NAMED RESIDUAL: the golden blobs' DMA list heads carry
//! 2 placeholder FetchDMAs per compute execution group — the compute
//! task-section descriptor-group fetches (rope: widths 40/96 = the
//! task.shave.range + invocation lists; m4: 352/224 = the DPU
//! invariant/variant lists), src rela'd to the task sections, dst =
//! the CMX task locations, no barrier masks. Their presence ALSO
//! flips the SyncDMA's ord bit (3rd on the queue → out-of-order).
//!
//! What this pass translates (the corpus path — every arm cited):
//! - `safeRunOnFunc` :381-478 — the queue scan, the
//!   ExecutionGroupAnalysis groups, the per-queue planning, the
//!   insertion, the finalize (orderExecutionTasksAndBarriers +
//!   postProcessBarrierOps are no-ops on the inserted form: the fetch
//!   tasks carry no barrier operands, so the barrier graph is
//!   untouched — the corpus arm of finalizeBarrierInfo :101-108).
//! - `planFetchDMAAndBarriersInsertionPerQueue` :136-243 (DPU) and
//!   `planFetchDMAAndBarriersInsertionPerQueueWithCommonSHVList`
//!   :245-378 (SHV) — the FULL driver: the FIRST-2-GROUPS arm one
//!   placeholder FetchDMA per (queue, group) at the queue head with
//!   NO wait/update barriers (the golden's fetch descriptors carry no
//!   barrier masks), then the ≥3-groups
//!   grand-parent/parent barrier-wiring arms (the reuse arm + the
//!   new-B1/B2 arm) — the mile-29 increment over the original
//!   first-2-groups translation (the header previously recorded the
//!   ≥3 arms as loud gaps; that note was stale — on qwen the pass
//!   takes the REUSE arm for all 194 groups, 198 FetchDMAs, 0 new
//!   barriers, matching the reference's own trace — qwen round 9).
//! - `createFetchDma` :66-70 → `VPURT::createFetchDMA`
//!   (wlm_legalization_utils.cpp:198-211): a VPURT.Task wrapping
//!   VPUIP.FetchDMA(dummy DDR in, dummy CMX_NN out, port 0,
//!   isOutOfOrder=false, the FetchDMAAttr), len 0 — "a DMA which
//!   copies 0 len data from DDR to CMX" (the placeholder form the
//!   later WLM machinery replaces; the FINAL fetch descriptors with
//!   the real widths/addresses are composed at serialization —
//!   ConvertFetchDmasToFetchTaskOps + UnrollFetchTaskOps, see
//!   elf_out/task_sections.rs).
//! - `realizePlannedInsertions` :113-167 — the dummy buffer pair
//!   (VPUIP::createDummyBuffer, in = DDR, out = CMX_NN :115-116) and
//!   the task creation at the queue head.
//!
//! The FetchDMAAttr corpus form (getFetchDMAAttr,
//! wlm_legalization_utils.cpp:227-258): FetchType::DescriptorGroup,
//! executor = the target queue's kind (DPU → DPUInvariant, SHAVE_ACT
//! → ActKernelRange — convertTargetToTaskType,
//! convert_fetch_dmas_to_fetch_task_ops.cpp:82-99), execGroupIdx =
//! the group index. Carried as the substrate attrs `fetch_executor` +
//! `exec_group_idx`.
//!
//! THE SERIALIZATION CONTRACT (the emitter side, cited here as the
//! pass's downstream): ConvertFetchDmasToFetchTaskOps groups the
//! placeholders per (tile, list, group, taskType) and creates one
//! VPURegMapped::FetchTaskOp per group carrying the group's primary +
//! secondary list start/end indexes (convert_fetch_dmas_to_fetch_task_
//! ops.cpp:113-151); UnrollFetchTaskOps rewrites each FetchTaskOp into
//! TWO NNDMAs — the primary list fetch and the secondary list fetch —
//! with `is_out_of_order` hardcoded TRUE (unroll_fetch_task_ops.cpp:
//! 105-137: `true, true, false, // is_out_of_order and is_critical`)
//! and the byte width = entryCount × binaryTaskSize (the
//! memref<count, size> views :64-78). That is why the golden's fetch
//! descriptors are out-of-order even at the queue head — the wave-12
//! "the fetch-task composer differs from dma_composer" note, now
//! owned.

use crate::vpux::core::barrier_info::{get_task_op_queues, BarrierInfo};
use crate::vpux::core::execution_group_analysis::ExecutionGroupAnalysis;
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.AddPlaceholderFetchDMAsPWLM";

pub struct AddPlaceholderFetchDMAsPWLMPass;

impl Pass for AddPlaceholderFetchDMAsPWLMPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/add_placeholder_fetch_dmas_pwlm.cpp (481 l) — the compute task-section descriptor-group fetches (the wave-12 named residual)"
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
            run_on_func(module, func, func_block)?;
        }
        Ok(())
    }
}

fn run_on_func(
    module: &mut IrContext,
    func: OpId,
    func_block: crate::vpux::ir::BlockId,
) -> Result<(), PassError> {
    // :384-396 — the analyses (BarrierInfo for the queues,
    // ExecutionGroupAnalysis for the groups)
    let mut barrier_info = BarrierInfo::new(module, func);
    barrier_info.build_task_queue_type_map(module);
    let queues = get_task_op_queues(module, func_block, 1, None);
    let groups = ExecutionGroupAnalysis::new_ir(module, func, &mut barrier_info);

    // :369-377 — firstTaskOp: the first task on the DMA_NN DDR queue,
    // or the first task op ("If we don't have any DMAs on supported
    // port and channel we can just place FetchDMA before first
    // TaskOp")
    let dma_p0_ddr = crate::vpux::core::barrier_info::TaskQueueType {
        exec_kind: crate::vpux::core::execution_group_analysis::ExecutorKind::DMA_NN,
        id: crate::vpux::core::barrier_info::get_dma_queue_id_encoding(
            0,
            crate::vpux::core::barrier_info::DmaChannelType::DDR,
        ),
    };
    let first_task = match queues.get(&dma_p0_ddr) {
        Some(v) if !v.is_empty() => barrier_info.get_task_op_at_index(module, v[0] as usize),
        _ => *module
            .block(func_block)
            .ops
            .iter()
            .find(|&&o| module.op(o).name.dialect == "VPURT" && module.op(o).name.op == "Task")
            .ok_or_else(|| PassError {
                pass: PASS,
                message: "Can not find TaskOp (add_placeholder_fetch_dmas_pwlm.cpp:371)".into(),
            })?,
    };

    // :398-404 — the DPU then SHV group lists; :139-149/:247-257 — the
    // FIRST-2-GROUPS arm over each queue; :151-243 (DPU) / :259-509
    // (SHV) — the ≥3-groups grand-parent/parent barrier-wiring arms
    // (the mile-29 increment: the LLM's queues pack 176 groups)
    let mut planned = PlannedInsertions::default();
    // :387-393 — the insertion points for the new buffers + barriers:
    // the first DeclareBuffer / DeclareVirtualBarrier in the func
    let first_declare_buffer =
        module.block(func_block).ops.iter().copied().find(|&o| {
            module.op(o).name.dialect == "VPURT" && module.op(o).name.op == "DeclareBuffer"
        });
    let first_declare_barrier = module.block(func_block).ops.iter().copied().find(|&o| {
        module.op(o).name.dialect == "VPURT" && module.op(o).name.op == "DeclareVirtualBarrier"
    });
    planned.buffer_insertion_point = first_declare_buffer;
    planned.barrier_insertion_point = first_declare_barrier;

    // :395-401 — the block ranges (the control-graph split) to check we
    // don't add deps between blocks
    let mut block_range: Vec<(usize, usize)> = vec![];
    for block_idx in 0..barrier_info.get_control_graph_block_count() {
        let (start, end) = barrier_info.get_control_graph_block_task_range(block_idx, false, true);
        block_range.push((start, end));
    }
    barrier_info.build_task_queue_type_map(module);
    let num_barriers_before = barrier_info.get_num_of_barrier_ops();

    let mut dep_cache: Option<(
        usize,
        Vec<crate::vpux::core::barrier_info::BitVector>,
        usize,
    )> = None;

    for (executor, map, is_shv) in [
        ("DPU", groups.get_dpu_execution_groups(), false),
        ("SHAVE_ACT", groups.get_act_shv_execution_groups(), true),
    ] {
        for (queue, queue_groups) in map.iter() {
            if is_shv {
                plan_fetch_dma_shv(
                    module,
                    &mut barrier_info,
                    &block_range,
                    queue_groups,
                    first_task,
                    &mut planned,
                    *queue,
                    &mut dep_cache,
                )?;
            } else {
                plan_fetch_dma_dpu(
                    module,
                    &mut barrier_info,
                    &block_range,
                    queue_groups,
                    first_task,
                    &mut planned,
                    *queue,
                    &mut dep_cache,
                )?;
            }
            let _ = executor;
        }
    }

    if planned.fetch_dmas_to_insert.is_empty() {
        // :411-414 — "No FetchDMAs to insert"
        barrier_info.clear_attributes(module);
        return Ok(());
    }

    // realizePlannedInsertions :113-167
    realize_planned_insertions(module, func_block, &mut barrier_info, &mut planned)?;

    // finalizeBarrierInfo :101-108 — update IR, verify schedules
    crate::vpux::backend::vpurt::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
        module,
        func,
        &mut barrier_info,
        true,
    )?;
    assert!(
        barrier_info.verify_control_graph_split(module),
        "Encountered split of control graph is incorrect"
    );
    barrier_info.clear_attributes(module);
    crate::vpux::backend::vpux_ip::barrier_optimization::post_process_barrier_ops(
        module, func_block,
    );

    // :425-441 — rebuild the analyses and verify the fetch deps
    let mut barrier_info2 = BarrierInfo::new(module, func);
    barrier_info2.build_task_queue_type_map(module);
    let groups2 = ExecutionGroupAnalysis::new_ir(module, func, &mut barrier_info2);
    verify_fetch_dma_dependencies(
        module,
        func_block,
        &mut barrier_info2,
        groups2.get_dpu_execution_groups(),
        "DPU",
    )?;
    verify_fetch_dma_dependencies(
        module,
        func_block,
        &mut barrier_info2,
        groups2.get_act_shv_execution_groups(),
        "SHAVE_ACT",
    )?;
    barrier_info2.clear_attributes(module);
    let num_barriers_after = barrier_info2.get_num_of_barrier_ops();
    eprintln!(
        "{PASS}: inserted {} FetchDMAs, {} barriers (before {num_barriers_before}, after \
         {num_barriers_after})",
        planned.fetch_dmas_to_insert.len(),
        num_barriers_after as i64 - num_barriers_before as i64
    );
    Ok(())
}

/// VPURT::IndexType — (index, Real/Dummy).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Ref {
    Real(usize),
    Dummy(usize),
}

/// FetchDMAData (cpp:49-55) — one planned fetch insertion.
struct FetchDmaData {
    /// insertionPoint — a REAL task index (the anchor task).
    insertion_point: usize,
    /// consumes / producesIn — barrier refs.
    consumes: Vec<Ref>,
    produces_in: Vec<Ref>,
    /// the FetchDMAAttr substrate form: the group's executor + queue
    /// id + group idx (getFetchDMAAttr :227-258).
    executor: String,
    queue_id: i64,
    tile_idx: i64,
    list_idx: i64,
    group_idx: i64,
}

#[derive(Default)]
struct PlannedInsertions {
    /// newBarrierIndex — the dummy barrier counter.
    new_barrier_index: usize,
    buffer_insertion_point: Option<OpId>,
    barrier_insertion_point: Option<OpId>,
    fetch_dmas_to_insert: Vec<FetchDmaData>,
    /// barrierAddConsumerProducerMap — barrier ref → (consumers,
    /// producers) as REAL task indices.
    barrier_add_consumer_producer_map: std::collections::BTreeMap<Ref, (Vec<usize>, Vec<usize>)>,
}

/// getFetchDMAAttr's tile/list derivation (task.cpp:198-222) over the
/// group-front task.
fn group_front_tile_list(
    module: &IrContext,
    barrier_info: &BarrierInfo,
    queue: crate::vpux::core::barrier_info::TaskQueueType,
    front_task: usize,
) -> (i64, i64) {
    let task_op = barrier_info.get_task_op_at_index(module, front_task);
    let inner = crate::vpux::core::barrier_info::get_inner_task_op(module, task_op);
    if module.op(inner).name.dialect == "VPUIP" && module.op(inner).name.op == "SW.Kernel" {
        let tile = module
            .get_attr(inner, "tile_index")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        let list = module
            .get_attr(inner, "list_index")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        (tile, list)
    } else {
        // DPU: the queue id is the tile index; all DPU tasks on list 0
        (queue.id as i64, 0)
    }
}

/// inSameTaskBlock (barrier_legalization_utils) — both task indices
/// inside one [start, end] block range.
pub(crate) fn in_same_task_block(a: usize, b: usize, block_range: &[(usize, usize)]) -> bool {
    block_range
        .iter()
        .any(|&(start, end)| a >= start && a <= end && b >= start && b <= end)
}

/// planFetchDMAAndBarriersInsertionPerQueue (:167-243) — the DPU arm.
#[allow(clippy::too_many_arguments)]
fn plan_fetch_dma_dpu(
    module: &IrContext,
    barrier_info: &mut BarrierInfo,
    block_range: &[(usize, usize)],
    execution_groups: &[crate::vpux::core::execution_group_analysis::ExecutionGroup],
    first_task: OpId,
    planned: &mut PlannedInsertions,
    queue: crate::vpux::core::barrier_info::TaskQueueType,
    dep_cache: &mut Option<(
        usize,
        Vec<crate::vpux::core::barrier_info::BitVector>,
        usize,
    )>,
) -> Result<(), PassError> {
    let fetch_dma_queue_type = crate::vpux::core::barrier_info::TaskQueueType {
        exec_kind: crate::vpux::core::execution_group_analysis::ExecutorKind::DMA_NN,
        id: crate::vpux::core::barrier_info::get_dma_queue_id_encoding(
            0,
            crate::vpux::core::barrier_info::DmaChannelType::DDR,
        ),
    };
    // Always populate for whatever is available for first 2 groups
    // (:139-149)
    let first_task_idx = barrier_info.get_index_of_task(module, first_task) as usize;
    for group_idx in 0..execution_groups.len().min(2) {
        let (tile_idx, list_idx) = group_front_tile_list(
            module,
            barrier_info,
            queue,
            execution_groups[group_idx][0] as usize,
        );
        planned.fetch_dmas_to_insert.push(FetchDmaData {
            insertion_point: first_task_idx,
            consumes: vec![],
            produces_in: vec![],
            executor: "DPU".to_string(),
            queue_id: queue.id as i64,
            tile_idx,
            list_idx,
            group_idx: group_idx as i64,
        });
    }
    if execution_groups.len() < 3 {
        return Ok(());
    }

    let mut group_idx = 2usize;
    let mut grand_parent_group = &execution_groups[0];
    let mut parent_group = &execution_groups[1];
    let mut current_group = &execution_groups[group_idx];
    while group_idx < execution_groups.len() {
        assert!(
            !grand_parent_group.is_empty(),
            "GrandParent execution group is empty"
        );
        assert!(!parent_group.is_empty(), "Parent execution group is empty");

        let first_task_parent_group = parent_group[0] as usize;
        let last_task_parent_group = *parent_group.last().unwrap() as usize;
        let last_task_grand_parent_group = *grand_parent_group.last().unwrap() as usize;

        // Find if there is an existing DMA that can be reused as
        // insertion point (:190-213)
        let mut reuse_dma: Option<usize> = None;
        let dma_task1 =
            barrier_info.get_next_task_on_queue(last_task_grand_parent_group, fetch_dma_queue_type);
        let dma_task2 =
            barrier_info.get_prev_task_on_queue(last_task_parent_group, fetch_dma_queue_type);
        if let (Some(t1), Some(t2)) = (dma_task1, dma_task2) {
            if t1 <= t2 {
                let mut current_dma = Some(t1);
                while let Some(cd) = current_dma {
                    if cd > t2 {
                        break;
                    }
                    if barrier_info.is_dep_from_task_a_to_task_b(
                        module,
                        last_task_grand_parent_group,
                        cd,
                        dep_cache,
                    ) && barrier_info.is_dep_from_task_a_to_task_b(
                        module,
                        cd,
                        last_task_parent_group,
                        dep_cache,
                    ) {
                        reuse_dma = Some(cd);
                        break;
                    }
                    current_dma = barrier_info.get_next_task_on_queue(cd, fetch_dma_queue_type);
                }
            }
        }

        let mut fetch_dma_data = FetchDmaData {
            insertion_point: 0,
            consumes: vec![],
            produces_in: vec![],
            executor: "DPU".to_string(),
            queue_id: queue.id as i64,
            tile_idx: 0,
            list_idx: 0,
            group_idx: group_idx as i64,
        };
        if let Some(reuse) = reuse_dma {
            // reuseDmaWaitBar -> FetchDMA -> reuseDMA (:215-221)
            fetch_dma_data.insertion_point = reuse - 1;
            for &wait_bar in barrier_info.get_wait_barriers(reuse).iter() {
                fetch_dma_data.consumes.push(Ref::Real(wait_bar as usize));
            }
        } else {
            let mut dummy_barrier_one_producer = last_task_grand_parent_group;
            let mut dummy_barrier_two_consumer = last_task_parent_group;

            // the sync-task consumer arm (:223-246)
            if !in_same_task_block(
                last_task_parent_group,
                dummy_barrier_one_producer,
                block_range,
            ) {
                let sync_point = barrier_info
                    .get_control_graph_sync_point(dummy_barrier_one_producer)
                    .expect("sync point");
                if dummy_barrier_one_producer != sync_point {
                    dummy_barrier_two_consumer = sync_point;
                } else {
                    let block_ind1 =
                        barrier_info.get_control_graph_block_index(dummy_barrier_one_producer);
                    let block_ind2 =
                        barrier_info.get_control_graph_block_index(last_task_parent_group);
                    if block_ind1 + 1 == block_ind2 {
                        dummy_barrier_two_consumer = last_task_parent_group;
                    } else {
                        dummy_barrier_two_consumer = barrier_info
                            .get_next_block_sync_point(dummy_barrier_one_producer)
                            .expect("No next block sync point found for FetchDMA consumer");
                    }
                }
            }

            // 1. LastOfGrandParent -> B1 (:248-253)
            let bar_one_dummy_idx = planned.new_barrier_index;
            planned.new_barrier_index += 1;
            planned
                .barrier_add_consumer_producer_map
                .entry(Ref::Dummy(bar_one_dummy_idx))
                .or_default()
                .1
                .push(dummy_barrier_one_producer);

            // 2. B1 -> FetchDMA -> B2 (:255-259)
            fetch_dma_data.insertion_point = dummy_barrier_one_producer;
            fetch_dma_data.consumes = vec![Ref::Dummy(bar_one_dummy_idx)];
            let bar_two_dummy_idx = planned.new_barrier_index;
            planned.new_barrier_index += 1;
            fetch_dma_data.produces_in = vec![Ref::Dummy(bar_two_dummy_idx)];

            // 3. B2 -> LastOfParent (or syncTask) (:261-266)
            planned
                .barrier_add_consumer_producer_map
                .entry(Ref::Dummy(bar_two_dummy_idx))
                .or_default()
                .0
                .push(dummy_barrier_two_consumer);
            let _ = first_task_parent_group;
        }

        let (tile_idx, list_idx) =
            group_front_tile_list(module, barrier_info, queue, current_group[0] as usize);
        fetch_dma_data.tile_idx = tile_idx;
        fetch_dma_data.list_idx = list_idx;
        planned.fetch_dmas_to_insert.push(fetch_dma_data);

        grand_parent_group = parent_group;
        parent_group = current_group;
        group_idx += 1;
        if group_idx < execution_groups.len() {
            current_group = &execution_groups[group_idx];
        }
    }
    Ok(())
}

/// planFetchDMAAndBarriersInsertionPerQueueWithCommonSHVList
/// (:245-509) — the SHV arm (the shared HW FIFO between SHV engines:
/// both last and last-1 tasks of a group must bracket the FetchDMA).
#[allow(clippy::too_many_arguments)]
fn plan_fetch_dma_shv(
    module: &IrContext,
    barrier_info: &mut BarrierInfo,
    block_range: &[(usize, usize)],
    execution_groups: &[crate::vpux::core::execution_group_analysis::ExecutionGroup],
    first_task: OpId,
    planned: &mut PlannedInsertions,
    queue: crate::vpux::core::barrier_info::TaskQueueType,
    dep_cache: &mut Option<(
        usize,
        Vec<crate::vpux::core::barrier_info::BitVector>,
        usize,
    )>,
) -> Result<(), PassError> {
    let fetch_dma_queue_type = crate::vpux::core::barrier_info::TaskQueueType {
        exec_kind: crate::vpux::core::execution_group_analysis::ExecutorKind::DMA_NN,
        id: crate::vpux::core::barrier_info::get_dma_queue_id_encoding(
            0,
            crate::vpux::core::barrier_info::DmaChannelType::DDR,
        ),
    };
    // Always populate for whatever is available for first 2 groups
    // (:247-257)
    let first_task_idx = barrier_info.get_index_of_task(module, first_task) as usize;
    for group_idx in 0..execution_groups.len().min(2) {
        let (tile_idx, list_idx) = group_front_tile_list(
            module,
            barrier_info,
            queue,
            execution_groups[group_idx][0] as usize,
        );
        planned.fetch_dmas_to_insert.push(FetchDmaData {
            insertion_point: first_task_idx,
            consumes: vec![],
            produces_in: vec![],
            executor: "SHAVE_ACT".to_string(),
            queue_id: queue.id as i64,
            tile_idx,
            list_idx,
            group_idx: group_idx as i64,
        });
    }
    if execution_groups.len() < 3 {
        return Ok(());
    }

    let mut group_idx = 2usize;
    let mut grand_parent_group = &execution_groups[0];
    let mut parent_group = &execution_groups[1];
    let mut traveling_group = &execution_groups[group_idx];
    while group_idx < execution_groups.len() {
        // If a current group exists we're sure that both grandParent
        // and parent groups have at least 2 tasks (:267-289)
        assert!(
            grand_parent_group.len() >= 2,
            "For group {group_idx} GrandParent execution group is incomplete"
        );
        let second_last_task_grand_parent_group =
            grand_parent_group[grand_parent_group.len() - 2] as usize;
        let last_task_grand_parent_group = *grand_parent_group.last().unwrap() as usize;
        assert!(
            parent_group.len() >= 2,
            "For group {group_idx} Parent execution group is incomplete"
        );
        let second_last_task_parent_group = parent_group[parent_group.len() - 2] as usize;
        let last_task_parent_group = *parent_group.last().unwrap() as usize;

        // Find if there is an existing DMA that can be reused (:291-316)
        let mut reuse_dma: Option<usize> = None;
        let dma_task1 =
            barrier_info.get_next_task_on_queue(last_task_grand_parent_group, fetch_dma_queue_type);
        let dma_task2 = barrier_info
            .get_prev_task_on_queue(second_last_task_parent_group, fetch_dma_queue_type);
        if let (Some(t1), Some(t2)) = (dma_task1, dma_task2) {
            if t1 <= t2 {
                let mut current_dma = Some(t1);
                while let Some(cd) = current_dma {
                    if cd > t2 {
                        break;
                    }
                    if barrier_info.is_dep_from_task_a_to_task_b(
                        module,
                        last_task_grand_parent_group,
                        cd,
                        dep_cache,
                    ) && barrier_info.is_dep_from_task_a_to_task_b(
                        module,
                        cd,
                        second_last_task_parent_group,
                        dep_cache,
                    ) {
                        reuse_dma = Some(cd);
                        break;
                    }
                    current_dma = barrier_info.get_next_task_on_queue(cd, fetch_dma_queue_type);
                }
            }
        }

        let mut fetch_dma_data = FetchDmaData {
            insertion_point: 0,
            consumes: vec![],
            produces_in: vec![],
            executor: "SHAVE_ACT".to_string(),
            queue_id: queue.id as i64,
            tile_idx: 0,
            list_idx: 0,
            group_idx: group_idx as i64,
        };
        if let Some(reuse) = reuse_dma {
            // reuseDmaWaitBar -> FetchDMA -> reuseDMA (:318-325)
            fetch_dma_data.insertion_point = reuse - 1;
            let wait_bars: Vec<usize> = barrier_info
                .get_wait_barriers(reuse)
                .iter()
                .map(|&b| b as usize)
                .collect();
            for &wait_bar in &wait_bars {
                fetch_dma_data.consumes.push(Ref::Real(wait_bar));
            }

            // the second-last grand-parent dep (:327-341)
            if !barrier_info.is_dep_from_task_a_to_task_b(
                module,
                second_last_task_grand_parent_group,
                last_task_grand_parent_group,
                dep_cache,
            ) && !barrier_info.is_dep_from_task_a_to_task_b(
                module,
                second_last_task_grand_parent_group,
                reuse,
                dep_cache,
            ) {
                let fetch_dma_wait_bar = wait_bars[0];
                planned
                    .barrier_add_consumer_producer_map
                    .entry(Ref::Real(fetch_dma_wait_bar))
                    .or_default()
                    .1
                    .push(second_last_task_grand_parent_group);
            }

            // the second-last parent dep (:343-360)
            if !barrier_info.is_dep_from_task_a_to_task_b(
                module,
                second_last_task_parent_group,
                last_task_parent_group,
                dep_cache,
            ) && !barrier_info.is_dep_from_task_a_to_task_b(
                module,
                reuse,
                last_task_parent_group,
                dep_cache,
            ) {
                for &wait_bar in barrier_info
                    .get_wait_barriers(second_last_task_parent_group)
                    .iter()
                {
                    planned
                        .barrier_add_consumer_producer_map
                        .entry(Ref::Real(wait_bar as usize))
                        .or_default()
                        .0
                        .push(last_task_parent_group);
                }
            }
        } else {
            let dummy_barrier_one_producer = last_task_grand_parent_group;
            let mut dummy_barrier_two_consumer = second_last_task_parent_group;

            // the sync-task consumer arm (:364-398)
            if !in_same_task_block(
                dummy_barrier_one_producer,
                dummy_barrier_two_consumer,
                block_range,
            ) {
                let sync_point = barrier_info
                    .get_control_graph_sync_point(dummy_barrier_one_producer)
                    .expect("sync point");
                if dummy_barrier_one_producer != sync_point {
                    dummy_barrier_two_consumer = sync_point;
                } else {
                    let block_ind1 =
                        barrier_info.get_control_graph_block_index(dummy_barrier_one_producer);
                    let block_ind2 =
                        barrier_info.get_control_graph_block_index(dummy_barrier_two_consumer);
                    if block_ind1 + 1 == block_ind2 {
                        dummy_barrier_two_consumer = second_last_task_parent_group;
                    } else {
                        dummy_barrier_two_consumer = barrier_info
                            .get_next_block_sync_point(dummy_barrier_one_producer)
                            .expect("No next block sync point found for FetchDMA consumer");
                    }
                }
            }

            // 1. LastOfGrandParent -> B1 (+ the second-last producer)
            // (:400-413)
            let bar_one_dummy_idx = planned.new_barrier_index;
            planned.new_barrier_index += 1;
            let producers = &mut planned
                .barrier_add_consumer_producer_map
                .entry(Ref::Dummy(bar_one_dummy_idx))
                .or_default()
                .1;
            producers.push(dummy_barrier_one_producer);
            if !barrier_info.is_dep_from_task_a_to_task_b(
                module,
                second_last_task_grand_parent_group,
                last_task_grand_parent_group,
                dep_cache,
            ) {
                producers.push(second_last_task_grand_parent_group);
            }

            // 2. B1 -> FetchDMA -> B2 (:415-419)
            fetch_dma_data.insertion_point = dummy_barrier_one_producer;
            fetch_dma_data.consumes = vec![Ref::Dummy(bar_one_dummy_idx)];
            let bar_two_dummy_idx = planned.new_barrier_index;
            planned.new_barrier_index += 1;
            fetch_dma_data.produces_in = vec![Ref::Dummy(bar_two_dummy_idx)];

            // 3. B2 -> SecondLastOfParent (or syncTask) (:421-436)
            let consumers = &mut planned
                .barrier_add_consumer_producer_map
                .entry(Ref::Dummy(bar_two_dummy_idx))
                .or_default()
                .0;
            consumers.push(dummy_barrier_two_consumer);
            if in_same_task_block(
                fetch_dma_data.insertion_point + 1,
                last_task_parent_group,
                block_range,
            ) && !barrier_info.is_dep_from_task_a_to_task_b(
                module,
                second_last_task_parent_group,
                last_task_parent_group,
                dep_cache,
            ) {
                consumers.push(last_task_parent_group);
            }
        }

        let (tile_idx, list_idx) =
            group_front_tile_list(module, barrier_info, queue, traveling_group[0] as usize);
        fetch_dma_data.tile_idx = tile_idx;
        fetch_dma_data.list_idx = list_idx;
        planned.fetch_dmas_to_insert.push(fetch_dma_data);

        grand_parent_group = parent_group;
        parent_group = traveling_group;
        group_idx += 1;
        if group_idx < execution_groups.len() {
            traveling_group = &execution_groups[group_idx];
        }
    }
    Ok(())
}

/// realizePlannedInsertions (:113-167) — create the dummy barriers +
/// the fetch tasks, then wire the barrier graph.
fn realize_planned_insertions(
    module: &mut IrContext,
    func_block: crate::vpux::ir::BlockId,
    barrier_info: &mut BarrierInfo,
    planned: &mut PlannedInsertions,
) -> Result<(), PassError> {
    // the dummy buffer pair (:114-116) — createDummyBuffer
    let dummy_ty = crate::vpux::ir::types::NdType::new(
        crate::vpux::ir::types::Shape(vec![0, 0, 0, 0]),
        crate::vpux::ir::types::DimsOrder::from_num_dims(4),
        crate::vpux::ir::types::ElemType::I32,
        crate::vpux::ir::types::MemoryKind::DDR,
    );
    let buffer_anchor = planned
        .buffer_insertion_point
        .unwrap_or_else(|| module.block(func_block).ops[0]);
    let make_dummy = |module: &mut IrContext, mem: crate::vpux::ir::types::MemoryKind| -> ValueId {
        let mut ty = dummy_ty.clone();
        ty.mem_kind = mem;
        let op = create_op_at(
            module,
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![ty.clone()],
            None,
            InsertPos::Before(buffer_anchor),
        );
        let section = match mem {
            crate::vpux::ir::types::MemoryKind::DDR => "DDR",
            _ => "CMX_NN",
        };
        module.set_attr(op, "section", Attribute::Str(section.to_string()));
        module.set_attr(
            op,
            "byte_offset",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        );
        module.op(op).results[0]
    };
    let in_val = make_dummy(module, crate::vpux::ir::types::MemoryKind::DDR);
    let out_val = make_dummy(module, crate::vpux::ir::types::MemoryKind::CMX_NN);

    // the dummy barriers (:120-126)
    let mut dummy_barriers: Vec<usize> = vec![];
    for _ in 0..planned.new_barrier_index {
        let idx = barrier_info.add_new_barrier(module, planned.barrier_insertion_point);
        dummy_barriers.push(idx);
    }

    // the fetch tasks (:128-135)
    let mut fetch_dmas: Vec<usize> = vec![];
    let mut fetch_task_ops: Vec<crate::vpux::ir::OpId> = vec![];
    for value in planned.fetch_dmas_to_insert.iter() {
        let insertion_point_op = barrier_info.get_task_op_at_index(module, value.insertion_point);
        let (task, _body) = create_fetch_dma_task(module, in_val, out_val);
        module.set_attr(
            task,
            "fetch_executor",
            Attribute::Str(value.executor.clone()),
        );
        module.set_attr(
            task,
            "fetch_queue_id",
            Attribute::Int {
                value: value.queue_id,
                width: 64,
            },
        );
        module.set_attr(
            task,
            "fetch_tile_idx",
            Attribute::Int {
                value: value.tile_idx,
                width: 64,
            },
        );
        module.set_attr(
            task,
            "fetch_list_idx",
            Attribute::Int {
                value: value.list_idx,
                width: 64,
            },
        );
        module.set_attr(
            task,
            "exec_group_idx",
            Attribute::Int {
                value: value.group_idx,
                width: 64,
            },
        );
        // :130-133 — the first 2 groups' fetches go BEFORE the anchor;
        // the rest AFTER it
        if value.group_idx < 2 {
            move_before(module, task, insertion_point_op);
        } else {
            move_after(module, task, insertion_point_op);
        }
        // createFetchDma's barrierInfo.addNewTaskOp (:66-70)
        let idx = barrier_info.add_new_task_op(module, task);
        fetch_dmas.push(idx);
        fetch_task_ops.push(task);
    }

    // adjust dependencies (:138-151) — updateBarriersForDma over the
    // resolved barrier indices
    let resolve_bar = |r: Ref| -> usize {
        match r {
            Ref::Real(i) => i,
            Ref::Dummy(i) => dummy_barriers[i],
        }
    };
    let resolve_task = |r: Ref| -> usize {
        match r {
            Ref::Real(i) => i,
            Ref::Dummy(i) => fetch_dmas[i],
        }
    };
    // ROUND-11 (the ≥3-group fetch barrier wiring's serialization
    // feed): the resolved per-fetch WAIT/UPDATE barrier ops, stamped
    // on the placeholder task — the CORPUS fetches (the first-2-group
    // arm) carry none and stay mask-less; the reuse/new-B1-B2 arms
    // (:215-221/:318-325/:244-255) wire the FetchTaskOp's barriers,
    // which UnrollFetchTaskOps SPLITS across the unrolled pair
    // (unroll_fetch_task_ops.cpp:121-125/:135-138 — the PRIMARY fetch
    // DMA inherits the FetchTask's waitBarriers, the SECONDARY its
    // updateBarriers); elf_out's fetch serializer composes the mask
    // words from these attrs.
    for (i, value) in planned.fetch_dmas_to_insert.iter().enumerate() {
        let wait_ops: Vec<i64> = value
            .consumes
            .iter()
            .map(|&c| barrier_info.get_barrier_op_at_index(resolve_bar(c)).0 as i64)
            .collect();
        let prod_ops: Vec<i64> = value
            .produces_in
            .iter()
            .map(|&p| barrier_info.get_barrier_op_at_index(resolve_bar(p)).0 as i64)
            .collect();
        if std::env::var("ZEOLITE_DEBUG_FETCH").is_ok() {
            eprintln!(
                "fetch-plan: i {i} group {} consumes {:?} produces {:?} wait_ops {wait_ops:?} prod_ops {prod_ops:?} task {:?}",
                value.group_idx, value.consumes, value.produces_in, fetch_task_ops[i]
            );
        }
        module.set_attr(
            fetch_task_ops[i],
            "fetch_wait_bar_ops",
            Attribute::IntArray(wait_ops),
        );
        module.set_attr(
            fetch_task_ops[i],
            "fetch_prod_bar_ops",
            Attribute::IntArray(prod_ops),
        );
        // ROUND-11 — THE OPERAND MATERIALIZATION: the placeholder
        // FetchDMA's wait/update barrier VALUES (the reference carries
        // them on the task — ConvertFetchDmasToFetchTaskOps reads
        // insertionDma.getWaitBarriers() and threads them into the
        // FetchTaskOp whose unrolled NNDMA pair splits them
        // (unroll_fetch_task_ops.cpp:121-138)); the corpus arm (the
        // first-2-groups placeholders, empty consumes) keeps the bare
        // operand frame and stays byte-identical.
        let wait_vals: Vec<crate::vpux::ir::ValueId> = value
            .consumes
            .iter()
            .map(|&c| {
                let bop = barrier_info.get_barrier_op_at_index(resolve_bar(c));
                module.op(bop).results[0]
            })
            .collect();
        let prod_vals: Vec<crate::vpux::ir::ValueId> = value
            .produces_in
            .iter()
            .map(|&p| {
                let bop = barrier_info.get_barrier_op_at_index(resolve_bar(p));
                module.op(bop).results[0]
            })
            .collect();
        let mut operands = wait_vals.clone();
        operands.extend(prod_vals.iter().copied());
        module.op_mut(fetch_task_ops[i]).operands = operands;
        module.set_attr(
            fetch_task_ops[i],
            "operandSegmentSizes",
            Attribute::IntArray(vec![wait_vals.len() as i64, prod_vals.len() as i64]),
        );
    }
    for (i, value) in planned.fetch_dmas_to_insert.iter().enumerate() {
        let dma_idx = fetch_dmas[i];
        for &produce in &value.produces_in {
            barrier_info.add_producer(resolve_bar(produce), dma_idx);
        }
        for &consume in &value.consumes {
            barrier_info.add_consumer(resolve_bar(consume), dma_idx);
        }
    }

    // the barrierAddConsumerProducerMap (:153-164)
    for (&index_type, value) in planned.barrier_add_consumer_producer_map.iter() {
        let real_barrier_idx = resolve_bar(index_type);
        for &consumer in &value.0 {
            barrier_info.add_consumer(real_barrier_idx, resolve_task(Ref::Real(consumer)));
        }
        for &producer in &value.1 {
            barrier_info.add_producer(real_barrier_idx, resolve_task(Ref::Real(producer)));
        }
    }
    Ok(())
}

/// setInsertionPointAfter(anchor) — land the task right after the
/// anchor.
fn move_after(module: &mut IrContext, task: OpId, anchor: OpId) {
    let block = module.op(anchor).block.expect("anchor in block");
    if let Some(cur) = module.op(task).block {
        module.blocks[cur.0 as usize].ops.retain(|&o| o != task);
    }
    module.append_to_block(task, block);
    let ops = &mut module.blocks[block.0 as usize].ops;
    let appended = ops.len() - 1;
    let p = ops.iter().position(|&o| o == anchor).unwrap();
    let o = ops.remove(appended);
    ops.insert(p + 1, o);
}

/// verifyFetchDmaDependencies (wlm_legalization_utils.cpp:279-378) —
/// FetchDMA for GroupN starts only after Group[N-2] finished and
/// before Group[N-1]'s last task.
fn verify_fetch_dma_dependencies(
    module: &IrContext,
    func_block: crate::vpux::ir::BlockId,
    barrier_info: &mut BarrierInfo,
    execution_group_list_map: &crate::vpux::core::execution_group_analysis::ExecutionGroupListMap,
    executor_name: &str,
) -> Result<(), PassError> {
    // the fetch tasks by (executor, queue, tile, list, group) — the
    // FetchDMAAttr key (getFetchDMAAttr :227-258)
    let mut fetch_task_map: std::collections::BTreeMap<(String, i64, i64, i64, i64), usize> =
        std::collections::BTreeMap::new();
    for &op in &module.block(func_block).ops {
        if !(module.op(op).name.dialect == "VPURT" && module.op(op).name.op == "Task") {
            continue;
        }
        let body = module.exec_body_block(op);
        let is_fetch =
            module.block(body).ops.iter().any(|&o| {
                module.op(o).name.dialect == "VPUIP" && module.op(o).name.op == "FetchDMA"
            });
        if !is_fetch {
            continue;
        }
        let key = (
            module
                .get_attr(op, "fetch_executor")
                .and_then(|a| a.as_str().map(|s| s.to_string()))
                .unwrap_or_default(),
            module
                .get_attr(op, "fetch_queue_id")
                .and_then(|a| a.as_int())
                .unwrap_or(0),
            module
                .get_attr(op, "fetch_tile_idx")
                .and_then(|a| a.as_int())
                .unwrap_or(0),
            module
                .get_attr(op, "fetch_list_idx")
                .and_then(|a| a.as_int())
                .unwrap_or(0),
            module
                .get_attr(op, "exec_group_idx")
                .and_then(|a| a.as_int())
                .unwrap_or(0),
        );
        let idx = barrier_info.get_index_of_task(module, op) as usize;
        fetch_task_map.insert(key, idx);
    }

    let mut dep_cache: Option<(
        usize,
        Vec<crate::vpux::core::barrier_info::BitVector>,
        usize,
    )> = None;
    for (queue, execution_groups) in execution_group_list_map.iter() {
        // 0 and 1 can be fetch simultaneously
        if execution_groups.len() < 3 {
            continue;
        }
        // SHV with the shared FIFO: check the last TWO tasks
        let num_of_group_last_tasks_to_check = if queue.exec_kind
            == crate::vpux::core::execution_group_analysis::ExecutorKind::SHAVE_ACT
        {
            2
        } else {
            1
        };
        for group_idx in 2..execution_groups.len() {
            let grand_parent_group = &execution_groups[group_idx - 2];
            let parent_group = &execution_groups[group_idx - 1];
            let traveling_group = &execution_groups[group_idx];

            let (tile_idx, list_idx) =
                group_front_tile_list(module, barrier_info, *queue, traveling_group[0] as usize);
            let key = (
                executor_name.to_string(),
                queue.id as i64,
                tile_idx,
                list_idx,
                group_idx as i64,
            );
            let Some(&fetch_task) = fetch_task_map.get(&key) else {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "{PASS}: verifyFetchDmaDependencies — no fetch task for {key:?}"
                    ),
                });
            };
            // Is FetchTask for Group N dependent on the last task(s) of
            // Group N-2
            let grand_parent_group_size = grand_parent_group.len();
            let num_to_check = num_of_group_last_tasks_to_check.min(grand_parent_group_size);
            for task_from_back in 0..num_to_check {
                let index = grand_parent_group_size - 1 - task_from_back;
                let gp_task = grand_parent_group[index] as usize;
                if !barrier_info.is_dep_from_task_a_to_task_b(
                    module,
                    gp_task,
                    fetch_task,
                    &mut dep_cache,
                ) {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "{PASS}: Fetch task {fetch_task} is not dependent on last task \
                             of Group N-2 {gp_task} (verifyFetchDmaDependencies)"
                        ),
                    });
                }
            }
            // Is last task(s) of Group N-1 dependent on the FetchTask
            let parent_group_size = parent_group.len();
            let num_to_check = num_of_group_last_tasks_to_check.min(parent_group_size);
            for task_from_back in 0..num_to_check {
                let index = parent_group_size - 1 - task_from_back;
                let p_task = parent_group[index] as usize;
                if !barrier_info.is_dep_from_task_a_to_task_b(
                    module,
                    fetch_task,
                    p_task,
                    &mut dep_cache,
                ) {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "{PASS}: Last task of Group N-1 {p_task} is not dependent on \
                             fetch task {fetch_task} (verifyFetchDmaDependencies)"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

/// VPURT::createFetchDMA (wlm_legalization_utils.cpp:198-211): the
/// task wrapper around VPUIP.FetchDMA(input, output_buff, port=0,
/// isOutOfOrder=false, fetch_dma attr) with NO wait/update barriers.
fn create_fetch_dma_task(
    module: &mut IrContext,
    input: ValueId,
    output: ValueId,
) -> (OpId, crate::vpux::ir::BlockId) {
    let ty = module.value(output).ty.clone();
    let anchor_block = module.module_block();
    let (task, body) = crate::vpux::ir::OpBuilder::new(module).create_with_body(
        OpName::new("VPURT", "Task"),
        vec![],
        vec![],
        anchor_block,
    );
    let fetch = crate::vpux::ir::OpBuilder::new(module).create(
        OpName::new("VPUIP", "FetchDMA"),
        vec![input, output],
        vec![ty],
        body,
    );
    module.set_attr(
        fetch,
        "port",
        Attribute::Int {
            value: 0,
            width: 32,
        },
    );
    module.set_attr(task, "operandSegmentSizes", Attribute::IntArray(vec![0, 0]));
    (task, body)
}

/// setInsertionPoint(anchor) — land the task right before the anchor
/// (the pass's "always first in the list" guarantee; consecutive
/// insertions preserve their planning order ahead of the anchor).
fn move_before(module: &mut IrContext, task: OpId, anchor: OpId) {
    let block = module.op(anchor).block.expect("anchor in block");
    if let Some(cur) = module.op(task).block {
        module.blocks[cur.0 as usize].ops.retain(|&o| o != task);
    }
    module.append_to_block(task, block);
    let ops = &mut module.blocks[block.0 as usize].ops;
    let appended = ops.len() - 1;
    let p = ops.iter().position(|&o| o == anchor).unwrap();
    let o = ops.remove(appended);
    ops.insert(p, o);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fetch_task_lands_before_the_queue_head() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        // one DMA task as the queue head
        let ddr = crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(vec![4]),
            crate::vpux::ir::types::DimsOrder::C,
            crate::vpux::ir::types::ElemType::F16,
            crate::vpux::ir::types::MemoryKind::DDR,
        );
        let (task, tbody) = crate::vpux::ir::OpBuilder::new(&mut ctx).create_with_body(
            OpName::new("VPURT", "Task"),
            vec![],
            vec![],
            body,
        );
        let arg = ctx.add_block_arg(body, ddr.clone());
        crate::vpux::ir::OpBuilder::new(&mut ctx).create(
            OpName::new("VPUIP", "NNDMA"),
            vec![arg, arg],
            vec![ddr],
            tbody,
        );
        ctx.set_attr(task, "operandSegmentSizes", Attribute::IntArray(vec![0, 0]));
        // move the task after creation (create_with_body anchors at
        // the given block already)
        let (fetch, fbody) = create_fetch_dma_task(&mut ctx, arg, arg);
        let _ = fbody;
        move_before(&mut ctx, fetch, task);
        let ops = ctx.block(body).ops.clone();
        let fp = ops.iter().position(|&o| o == fetch).unwrap();
        let tp = ops.iter().position(|&o| o == task).unwrap();
        assert!(fp < tp, "the fetch placeholder must precede the queue head");
        // the inner op is the FetchDMA form
        let inner = ctx.block(fbody).ops[0];
        assert_eq!(ctx.op(inner).name.op, "FetchDMA");
    }
}
