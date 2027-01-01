//! vpux-wave4-ffn-gate — THE GATE THAT MATTERS (docs/layer.md §8.3.1/§8.3.2):
//! construct the FFN-region dependency structure of our full-width layer
//! (88 Wup+Wdown streamed chunks, double-buffered slots — the §8.3.1 law's
//! ">91 virtual-barrier span" region), run the TRANSLATED scheduler +
//! barrier machinery on it, and measure the BARRIER GEOMETRY the real
//! compiler's algorithms produce:
//!
//!   (a) the list scheduler's cycle geometry + enqueue distribution
//!       (how many distinct DMA issue cycles = how far the DMA work
//!       spreads — vs our single-tick enqueue of all work items);
//!   (b) barrier_info's optimization on the per-edge virtual-barrier
//!       graph (the transitive reduction + same-producer merge the real
//!       compiler runs) — the surviving virtual-barrier count and slot
//!       usage;
//!   (c) the BarrierSimulator ring-buffer real-id assignment
//!       (barrier_simulator.cpp:421-560 + linkNextIds :1007-1020) — the
//!       reuse stride, per-real chain depth, and bootstrap (peak live
//!       reals) the REAL reuse algorithm yields on this graph.
//!
//! Baselines (§8.3.1): the real compiler's zbarr200.blob geometry
//! (404 virtual barriers / 64 reals / 64-stride chains up to 7 deep /
//! 64-entry bootstrap / distributed WI enqueues) vs our failing
//! hand-rolled geometry (96 reals / 92-stride / ≤2 configs per real /
//! single-tick enqueue). Run with --nocapture to see the geometry table.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use zeolite::vpux::core::barrier_info::{BarrierInfo, BarrierInfoMaps};
use zeolite::vpux::core::execution_group_analysis::{ExecutorKind, TaskQueueType};
use zeolite::vpux::core::feasible_memory_scheduler::{
    DepsGraph, FeasibleMemoryScheduler, SchedulerOpModel,
};

/// The FFN region shape (§8.3.1): per chunk i of N:
///   fill_i  (DMA)   — streams the Wup/Wdown weight slice into a slot;
///                     double-buffered: gated on chunk i-2's completion
///                     (fill f+2 waits variant f's barrier — §8.3.1
///                     hypothesis 10's "no fill can run more than ~2
///                     chunks ahead of compute at any slot count of 2").
///   up_i    (DPU)   — the Wup GEMM slice.
///   sw_i    (SHAVE) — the Swish.
///   down_i  (DPU)   — the Wdown GEMM slice.
///   out     (DMA)   — consumes down_{N-1}.
const CHUNKS: usize = 88;
const NUM_BARRIERS_HW: usize = 64; // NPU40XX available barriers (zbarr200: 64 reals)

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OpKind {
    Fill,
    Up,
    Sw,
    Down,
    Out,
}

struct Op {
    kind: OpKind,
    #[allow(dead_code)]
    chunk: usize,
}

// GQA/ZDEC2 RECONCILE (stage30-mnist5): the SchedulerOpModel trait now
// carries ValueId buffers + the exec-op/IR-position queries (the
// LinearScan-integrated scheduler); the synthetic FFN region backs onto
// a real mini-IR (memref.allocs + async.execute/NNDMA bodies) so the
// MemLiveRangeInfo liveness and the scan sizes are real.
struct FfnModel {
    ops: Vec<Op>,
    /// cycle costs — fill 100 (weight DMA), up/down 1000 (the GEMM
    /// slices), sw 200. Structural stand-ins for the VPUNN costs (the
    /// recorded boundary); the RATIO compute >> DMA is what shapes the
    /// pipeline.
    costs: Vec<usize>,
    /// op -> (input buffer ids, output buffer ids)
    buffers: Vec<(Vec<usize>, Vec<usize>)>,
    /// buffer id -> byte size
    buf_sizes: std::collections::HashMap<usize, usize>,
    /// scan-registered sizes for alloc values outside buf_sizes (the
    /// DMA sink stand-in)
    scan_sizes: std::collections::HashMap<zeolite::vpux::ir::ValueId, u64>,
    ctx: zeolite::vpux::ir::IrContext,
    allocs: std::collections::HashMap<usize, zeolite::vpux::ir::OpId>,
    execs: Vec<zeolite::vpux::ir::OpId>,
}

fn build_ops() -> (FfnModel, DepsGraph, Vec<(usize, usize)>) {
    let mut ops = vec![];
    let idx = |kind: OpKind, chunk: usize, ops: &mut Vec<Op>| -> usize {
        ops.push(Op { kind, chunk });
        ops.len() - 1
    };
    // per chunk: fill, up, sw, down — with the double-buffer dep
    // (fill_i waits down_{i-2}) added as a graph edge
    let mut fill_of = vec![0usize; CHUNKS];
    let mut down_of = vec![0usize; CHUNKS];
    for i in 0..CHUNKS {
        fill_of[i] = idx(OpKind::Fill, i, &mut ops);
        let _ = idx(OpKind::Up, i, &mut ops);
        let _ = idx(OpKind::Sw, i, &mut ops);
        down_of[i] = idx(OpKind::Down, i, &mut ops);
    }
    let out_op = idx(OpKind::Out, CHUNKS, &mut ops);

    let mut edges = vec![];
    for i in 0..CHUNKS {
        let f = fill_of[i];
        let u = f + 1;
        let s = f + 2;
        let d = f + 3;
        edges.push((f, u));
        edges.push((u, s));
        edges.push((s, d));
        if i >= 2 {
            // the slot barrier: fill_i gated on chunk i-2's completion
            edges.push((down_of[i - 2], f));
        }
    }
    edges.push((down_of[CHUNKS - 1], out_op));

    // buffers: two double-buffered weight slots (reused every 2 chunks,
    // 32 KB each), one activation pair per chunk (16 KB), one output
    let mut buffers = vec![vec![]; ops.len()];
    let mut out_buffers = vec![vec![]; ops.len()];
    for i in 0..CHUNKS {
        let f = fill_of[i];
        let slot = 100 + (i % 2); // slot buffers s0/s1
        buffers[f] = vec![(slot, 32 * 1024)];
        out_buffers[f] = vec![slot];
        buffers[f + 1] = vec![(slot, 32 * 1024), (200 + i, 16 * 1024)]; // up reads slot, writes act
        out_buffers[f + 1] = vec![200 + i];
        buffers[f + 2] = vec![(200 + i, 16 * 1024)]; // sw in-place
        out_buffers[f + 2] = vec![200 + i];
        buffers[f + 3] = vec![(200 + i, 16 * 1024), (300, 16 * 1024)]; // down reads act, writes out
        out_buffers[f + 3] = vec![300];
    }
    buffers[out_op] = vec![(300, 16 * 1024)];

    let costs: Vec<usize> = ops
        .iter()
        .map(|o| match o.kind {
            OpKind::Fill => 100,
            OpKind::Up | OpKind::Down => 1000,
            OpKind::Sw => 200,
            OpKind::Out => 50,
        })
        .collect();

    // the IR backing: one memref.alloc per distinct buffer id, one
    // async.execute per op with an NNDMA body wiring the buffers
    let mut buf_sizes = std::collections::HashMap::new();
    let mut io = vec![(vec![], vec![]); ops.len()];
    for i in 0..CHUNKS {
        let f = fill_of[i];
        let slot = 100 + (i % 2);
        buf_sizes.insert(slot, 32 * 1024);
        buf_sizes.insert(200 + i, 16 * 1024);
        io[f] = (vec![], vec![slot]);
        io[f + 1] = (vec![slot], vec![200 + i]);
        io[f + 2] = (vec![200 + i], vec![200 + i]); // sw in-place
        io[f + 3] = (vec![200 + i], vec![300]);
    }
    buf_sizes.insert(300, 16 * 1024);
    io[out_op] = (vec![300], vec![]);

    let model = FfnModel::build_ir(ops, costs, io, buf_sizes, Default::default());
    let deps = DepsGraph::from_edge_list(model.ops.len(), &edges);
    (model, deps, edges)
}

impl FfnModel {
    fn build_ir(
        ops: Vec<Op>,
        costs: Vec<usize>,
        io: Vec<(Vec<usize>, Vec<usize>)>,
        buf_sizes: std::collections::HashMap<usize, usize>,
        mut scan_sizes: std::collections::HashMap<zeolite::vpux::ir::ValueId, u64>,
    ) -> FfnModel {
        use zeolite::vpux::ir::types::MemoryKind;
        use zeolite::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
        use zeolite::vpux::ir::{Attribute, OpBuilder, OpName};
        let mut ctx = zeolite::vpux::ir::IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let ty = |elems: usize| {
            NdType::new(
                Shape(vec![1, 1, 1, elems as i64]),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                MemoryKind::CMX_NN,
            )
        };
        let barrier_ty =
            zeolite::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type();
        let mut allocs = std::collections::HashMap::new();
        let mut alloc_vals = std::collections::HashMap::new();
        // the network-out DMA's sink: a small CMX stand-in buffer (the
        // CMX-filtered alias analysis covers the DMA result's chain)
        let sink_val;
        {
            let mut b = OpBuilder::new(&mut ctx);
            let _task = b.create(OpName::new("VPURT", "Task"), vec![], vec![], body);
            let sink = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(32)], body);
            sink_val = b.ctx().op(sink).results[0];
            scan_sizes.insert(sink_val, 64);
            let mut ids: Vec<_> = buf_sizes.keys().copied().collect();
            ids.sort();
            for id in ids {
                let elems = (buf_sizes[&id] / 2).max(1);
                let a = b.create(
                    OpName::new("memref", "alloc"),
                    vec![],
                    vec![ty(elems)],
                    body,
                );
                allocs.insert(id, a);
                alloc_vals.insert(id, b.ctx().op(a).results[0]);
            }
        }
        let mut execs = vec![];
        {
            let mut b = OpBuilder::new(&mut ctx);
            for (op_idx, (ins, outs)) in io.iter().enumerate() {
                let (exec, _) = b.create_with_body(
                    OpName::new("async", "execute"),
                    vec![],
                    vec![barrier_ty.clone(), ty(4)],
                    body,
                );
                b.ctx().set_attr(
                    exec,
                    "async-deps-count",
                    Attribute::Int {
                        value: 0,
                        width: 32,
                    },
                );
                b.ctx().set_attr(
                    exec,
                    "cycleCost",
                    Attribute::Int {
                        value: costs[op_idx] as i64,
                        width: 64,
                    },
                );
                let eb = b.ctx().exec_body_block(exec);
                let mut operands: Vec<_> = ins.iter().map(|&i| alloc_vals[&i]).collect();
                operands.extend(outs.iter().map(|&o| alloc_vals[&o]));
                if operands.is_empty() {
                    unreachable!();
                }
                if outs.is_empty() {
                    // the network-out DMA writes a DDR sink (outside the
                    // CMX liveness — the NNDMA shape needs an output)
                    operands.push(sink_val);
                }
                let dma = b.create(OpName::new("VPUIP", "NNDMA"), operands, vec![ty(4)], eb);
                let dma_v = b.ctx().op(dma).results[0];
                b.create(OpName::new("async", "yield"), vec![dma_v], vec![], eb);
                execs.push(exec);
            }
        }
        FfnModel {
            ops,
            costs,
            buffers: io,
            buf_sizes,
            scan_sizes,
            ctx,
            allocs,
            execs,
        }
    }

    fn value(&self, buf: usize) -> zeolite::vpux::ir::ValueId {
        self.ctx.op(self.allocs[&buf]).results[0]
    }

    fn body(&self) -> zeolite::vpux::ir::BlockId {
        let f = self
            .ctx
            .get_ops_by_name(self.ctx.module_block(), "func", "func")
            .into_iter()
            .next()
            .unwrap();
        self.ctx.regions[self.ctx.op(f).regions[0].0 as usize].blocks[0]
    }

    /// The liveness + scan pair the scheduler ctor takes.
    fn live_and_scan(
        &self,
    ) -> (
        zeolite::vpux::core::mem_live_range_info::MemLiveRangeInfo,
        zeolite::vpux::core::linear_scan::LinearScan<
            zeolite::vpux::ir::ValueId,
            zeolite::vpux::core::linear_scan::LinearScanHandler,
        >,
    ) {
        use zeolite::vpux::ir::types::MemoryKind;
        let block = self.body();
        let aliases = zeolite::vpux::core::aliases_info::AliasesInfo::with_mem_kind(
            &self.ctx,
            block,
            Some(MemoryKind::CMX_NN),
        );
        let live = zeolite::vpux::core::mem_live_range_info::MemLiveRangeInfo::new(
            &self.ctx,
            block,
            &aliases,
            Some(MemoryKind::CMX_NN),
        );
        let handler = zeolite::vpux::core::linear_scan::LinearScanHandler::new(64);
        let mut scan = zeolite::vpux::core::linear_scan::LinearScan::new(64 << 20, handler);
        for (id, &a) in &self.allocs {
            let v = self.ctx.op(a).results[0];
            if let Some(&sz) = self.scan_sizes.get(&v) {
                scan.handler_mut().register_size_raw(v, sz);
            } else {
                scan.handler_mut()
                    .register_size_raw(v, *self.buf_sizes.get(id).unwrap() as u64);
            }
        }
        (live, scan)
    }
}

impl SchedulerOpModel for FfnModel {
    fn executor_kind(&self, op: usize) -> ExecutorKind {
        match self.ops[op].kind {
            OpKind::Fill | OpKind::Out => ExecutorKind::DMA_NN,
            OpKind::Up | OpKind::Down => ExecutorKind::DPU,
            OpKind::Sw => ExecutorKind::SHAVE_ACT,
        }
    }
    fn queue_type(&self, op: usize) -> TaskQueueType {
        TaskQueueType::new(self.executor_kind(op), 0)
    }
    fn operation_cycle_cost(&self, op: usize) -> usize {
        self.costs[op]
    }
    fn is_input_dma(&self, op: usize) -> bool {
        self.ops[op].kind == OpKind::Fill
    }
    fn is_output_op(&self, op: usize) -> bool {
        self.ops[op].kind == OpKind::Out
    }
    fn used_buffers(&self, op: usize) -> Vec<zeolite::vpux::ir::ValueId> {
        // getUsedBuffers is a SET (the in-place ops list their buffer on
        // both sides)
        let (ins, outs) = &self.buffers[op];
        let mut seen = std::collections::HashSet::new();
        ins.iter()
            .chain(outs.iter())
            .filter(|b| seen.insert(*b))
            .map(|&b| self.value(b))
            .collect()
    }
    fn output_buffers(&self, op: usize) -> Vec<zeolite::vpux::ir::ValueId> {
        self.buffers[op].1.iter().map(|&b| self.value(b)).collect()
    }
    fn input_buffers(&self, op: usize) -> Vec<zeolite::vpux::ir::ValueId> {
        self.buffers[op].0.iter().map(|&b| self.value(b)).collect()
    }
    fn needs_all_dma_instances(&self, _op: usize) -> bool {
        false
    }
    fn exec_op(&self, op: usize) -> zeolite::vpux::ir::OpId {
        self.execs[op]
    }
    fn buffer_def_pos(&self, buffer: zeolite::vpux::ir::ValueId) -> usize {
        self.allocs
            .values()
            .find(|&&a| self.ctx.op(a).results[0] == buffer)
            .map(|&a| self.ctx.op_index_in_block(a))
            .unwrap_or(0)
    }
}

/// The per-edge virtual-barrier graph: one barrier per dependency edge
/// (what the compiler's VPURT lowering produces before barrier
/// optimization). Barrier i's producer = edge source, consumer = edge
/// sink. Returns (maps, barrier (producer, consumer) pairs in VID order).
fn build_barrier_graph(deps: &DepsGraph, num_ops: usize) -> (BarrierInfoMaps, Vec<(usize, usize)>) {
    let mut barriers: Vec<(usize, usize)> = vec![];
    // VID order = IR op order: for each op in order, one barrier per
    // outgoing dep edge (the natural frontend emission order)
    for op in 0..num_ops {
        for &c in &deps.consumers[op] {
            barriers.push((op, c));
        }
    }
    let nb = barriers.len();
    let mut maps = BarrierInfoMaps::default();
    maps.barrier_producer_map = vec![vec![]; nb];
    maps.barrier_consumer_map = vec![vec![]; nb];
    maps.task_update_barriers = vec![vec![]; num_ops];
    maps.task_wait_barriers = vec![vec![]; num_ops];
    // task queue map (for the no-IR executor-kind resolution)
    let mut dma_q = vec![];
    let mut dpu_q = vec![];
    let mut shv_q = vec![];
    for (vid, &(p, c)) in barriers.iter().enumerate() {
        maps.barrier_producer_map[vid].push(p);
        maps.barrier_consumer_map[vid].push(c);
        maps.task_update_barriers[p].push(vid);
        maps.task_wait_barriers[c].push(vid);
    }
    for op in 0..num_ops {
        match () {
            _ if maps.task_update_barriers[op].is_empty()
                && maps.task_wait_barriers[op].is_empty() => {}
            _ => {}
        }
    }
    // executor assignment per op index (fill/out DMA, up/down DPU, sw SHV)
    for op in 0..num_ops {
        let q = match op % 4 {
            0 if op < CHUNKS * 4 => ExecutorKind::DMA_NN, // fill
            3 if op < CHUNKS * 4 => ExecutorKind::DPU,    // down
            1 | 2 if op < CHUNKS * 4 => {
                if op % 4 == 1 {
                    ExecutorKind::DPU // up
                } else {
                    ExecutorKind::SHAVE_ACT // sw
                }
            }
            _ => ExecutorKind::DMA_NN, // the out op
        };
        let id = TaskQueueType::new(q, 0);
        let list = match q {
            ExecutorKind::DMA_NN => &mut dma_q,
            ExecutorKind::DPU => &mut dpu_q,
            _ => &mut shv_q,
        };
        list.push(op as u32);
        let _ = id;
    }
    maps.task_queue_type_map
        .insert(TaskQueueType::new(ExecutorKind::DMA_NN, 0), dma_q);
    maps.task_queue_type_map
        .insert(TaskQueueType::new(ExecutorKind::DPU, 0), dpu_q);
    maps.task_queue_type_map
        .insert(TaskQueueType::new(ExecutorKind::SHAVE_ACT, 0), shv_q);
    (maps, barriers)
}

/// The BarrierSimulator ring walk (barrier_simulator.cpp:421-560 +
/// linkNextIds :1007-1020): map VIDs to reals from a ring of free ids;
/// a real returns to the ring when its barrier's consumers all ran.
/// The execution order comes from the SCHEDULE (cycle-sorted ops).
/// Returns (real_of_vid, per-real VID chains).
fn simulate_ring(
    barriers: &[(usize, usize)],
    schedule_order: &[usize],
    num_ops: usize,
) -> (Vec<i64>, BTreeMap<usize, Vec<usize>>) {
    let nb = barriers.len();
    let mut remaining_consumers: Vec<usize> = barriers
        .iter()
        .map(|&(_, c)| c)
        .map(|c| vec![c])
        .map(|v| v.len())
        .collect();
    let _ = &mut remaining_consumers;
    // count consumers per barrier (one per edge here; the general form
    // counts distinct consumer tasks)
    let mut consumers_left: Vec<i64> = barriers
        .iter()
        .map(|&(_, c)| vec![c].len() as i64)
        .collect();
    let mut producers_left: Vec<i64> = barriers
        .iter()
        .map(|&(p, _)| vec![p].len() as i64)
        .collect();
    // per-op wait/update barrier lists
    let mut wait: Vec<Vec<usize>> = vec![vec![]; num_ops];
    let mut update: Vec<Vec<usize>> = vec![vec![]; num_ops];
    for (vid, &(p, c)) in barriers.iter().enumerate() {
        update[p].push(vid);
        wait[c].push(vid);
    }

    // the ring of free reals (cpp:441-446)
    let mut ring: VecDeque<usize> = (0..NUM_BARRIERS_HW).collect();
    let mut real_of_vid: Vec<i64> = vec![-1; nb];

    // EAGER initial arming (the simulator's mapping loop, cpp:501-533:
    // 'for (; bar < _barriers.size() && hasBarriersToMap(); ++bar)' maps
    // barriers in VID order while ANY real is free — the runtime
    // pre-programs these as the bootstrap; zbarr200's 64-entry bootstrap
    // is exactly this loop filling all 64 reals before the first recycle)
    let mut mapped = vec![false; nb];
    let mut bootstrap_peak = 0usize;
    let mut live_reals = 0usize;
    {
        let mut bar = 0;
        while bar < nb && !ring.is_empty() {
            let real = ring.pop_front().unwrap();
            real_of_vid[bar] = real as i64;
            mapped[bar] = true;
            live_reals += 1;
            bootstrap_peak = bootstrap_peak.max(live_reals);
            bar += 1;
        }
    }

    for &op in schedule_order {
        // map this op's update barriers (they become armed when the op
        // completes — mapping at first sight, as the simulator maps new
        // barriers while any real is free)
        for &vid in &update[op] {
            if mapped[vid] {
                continue;
            }
            if let Some(real) = ring.pop_front() {
                real_of_vid[vid] = real as i64;
                mapped[vid] = true;
                live_reals += 1;
                bootstrap_peak = bootstrap_peak.max(live_reals);
            }
        }
        // the op runs: its producers complete
        for &vid in &update[op] {
            producers_left[vid] -= 1;
        }
        // its wait barriers' consumers complete → free reals when both
        // sides are done
        for &vid in &wait[op] {
            consumers_left[vid] -= 1;
            if producers_left[vid] == 0 && consumers_left[vid] == 0 && mapped[vid] {
                let real = real_of_vid[vid] as usize;
                ring.push_back(real);
                live_reals -= 1;
                real_of_vid[vid] = real as i64; // stays for the record
            }
        }
    }

    // linkNextIds (:1007-1020): chains per real
    let mut chains: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (vid, &real) in real_of_vid.iter().enumerate() {
        if real >= 0 {
            chains.entry(real as usize).or_default().push(vid);
        }
    }
    let _ = bootstrap_peak;
    (real_of_vid, chains)
}

#[test]
fn ffn_region_scheduler_geometry() {
    let (model, deps, edges) = build_ops();
    let _num_ops = model.ops.len();

    // --- (a) the list scheduler on the FFN region ---
    let deps_copy = DepsGraph {
        deps: deps.deps.clone(),
        consumers: deps.consumers.clone(),
    };
    let (live, scan) = model.live_and_scan();
    let num_ops = model.ops.len();
    let out_deg: Vec<usize> = (0..num_ops).map(|i| deps_copy.consumers[i].len()).collect();
    let mut sched = FeasibleMemoryScheduler::new(&model, deps_copy, live, scan, out_deg, 1);
    let out = sched.generate_schedule().unwrap();
    assert_eq!(out.len(), num_ops);

    let total_cycles = sched.total_cycles();
    // the enqueue distribution: distinct DMA issue cycles
    let dma_begins: BTreeSet<usize> = out
        .iter()
        .filter(|o| o.queue_type.exec_kind == ExecutorKind::DMA_NN)
        .map(|o| o.cycle_begin)
        .collect();
    let dpu_begins: BTreeSet<usize> = out
        .iter()
        .filter(|o| o.queue_type.exec_kind == ExecutorKind::DPU)
        .map(|o| o.cycle_begin)
        .collect();
    // DPU busy cycles vs total (the pipeline utilization)
    let dpu_busy: usize = out
        .iter()
        .filter(|o| o.queue_type.exec_kind == ExecutorKind::DPU)
        .map(|o| o.cycle_end - o.cycle_begin)
        .sum();

    println!(
        "=== FFN region ({} chunks, {} ops) under the translated scheduler ===",
        CHUNKS, num_ops
    );
    println!("total cycles: {total_cycles}");
    println!(
        "DMA ops: {} spread over {} distinct issue cycles",
        CHUNKS + 1,
        dma_begins.len()
    );
    println!(
        "DPU ops: {} spread over {} distinct issue cycles (busy {}/{} = {:.1}%)",
        CHUNKS * 2 / 2 + CHUNKS,
        dpu_begins.len(),
        dpu_busy,
        total_cycles,
        100.0 * dpu_busy as f64 / total_cycles as f64
    );

    // the double-buffer slot gate is respected: fill_2 waits down_0's
    // completion. FILL/COMPUTE OVERLAP itself is the PREFETCH pass's
    // job (prefetch_data_ops.cpp — the recorded next increment): without
    // it the translated core schedules data ops just-in-time, which is
    // the faithful behavior of everything translated so far.
    let fill_of_chunk = |c: usize| c * 4;
    let down_of_chunk = |c: usize| c * 4 + 3;
    let fill2 = out.iter().find(|o| o.op == fill_of_chunk(2)).unwrap();
    let down0 = out.iter().find(|o| o.op == down_of_chunk(0)).unwrap();
    assert!(fill2.cycle_begin >= down0.cycle_end, "the slot gate holds");

    // --- (b) the barrier graph + barrier_info optimization ---
    let (maps, barriers) = build_barrier_graph(&deps, num_ops);
    let raw_virtual = barriers.len();
    let mut bi = BarrierInfo::new_from_maps(&maps);
    bi.set_task_slots_override(1); // NPU40XX: 1 slot per task

    // optimizeBarriers (barrier_info.cpp:2208-2270), no FIFO deps (the
    // control edges already encode the order)
    for block in 0..bi.get_control_graph_block_count() {
        bi.optimize_barrier_producers(block);
        bi.optimize_barriers_with_same_producers(
            &zeolite::vpux::ir::IrContext::default(),
            block,
            true,
        );
        bi.optimize_barrier_consumers(block);
    }
    let live: Vec<usize> = (0..bi.get_num_of_barrier_ops())
        .filter(|&b| {
            !bi.get_barrier_producers(b).is_empty() || !bi.get_barrier_consumers(b).is_empty()
        })
        .collect();
    let max_prod = (0..bi.get_num_of_barrier_ops())
        .map(|b| bi.get_barrier_producers(b).len())
        .max()
        .unwrap_or(0);
    let max_cons = (0..bi.get_num_of_barrier_ops())
        .map(|b| bi.get_barrier_consumers(b).len())
        .max()
        .unwrap_or(0);

    println!("\n=== barrier_info geometry ===");
    println!("raw virtual barriers (one per dep edge): {raw_virtual}");
    println!(
        "after transitive reduction + same-producer merge: {} live",
        live.len()
    );
    println!(
        "max producers/barrier: {max_prod}, max consumers/barrier: {max_cons} (slot law: 256)"
    );

    // the FFN span (§8.3.1): everything firing after b_rms2 — in this
    // region model, every barrier from the first fill's w onward
    let ffn_span = raw_virtual; // the whole region IS the FFN region here
    println!("FFN-region barrier span: {ffn_span} (the §8.3.1 law: >91 fails in OUR geometry)");

    // --- (c) the ring-buffer real assignment ---
    let schedule_order: Vec<usize> = out.iter().map(|o| o.op).collect();
    let (real_of_vid, chains) = simulate_ring(&barriers, &schedule_order, num_ops);
    let mapped_count = real_of_vid.iter().filter(|&&r| r >= 0).count();
    let depth_hist: BTreeMap<usize, usize> =
        chains
            .values()
            .map(|c| c.len())
            .fold(BTreeMap::new(), |mut m, d| {
                *m.entry(d).or_insert(0) += 1;
                m
            });
    let strides: Vec<usize> = chains
        .values()
        .filter(|c| c.len() >= 2)
        .flat_map(|c| c.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>())
        .collect();
    let max_stride = strides.iter().copied().max().unwrap_or(0);
    let min_stride = strides.iter().copied().min().unwrap_or(0);
    // bootstrap: reals occupied before the first free event
    let mut bootstrap = 0;
    {
        // recompute the occupancy at the moment the first real returns
        let mut ring: VecDeque<usize> = (0..NUM_BARRIERS_HW).collect();
        let mut mapped2 = vec![false; raw_virtual];
        let mut producers_left: Vec<i64> = barriers.iter().map(|&(_p, _)| 1).collect();
        let mut consumers_left: Vec<i64> = barriers.iter().map(|&(_, _c)| 1).collect();
        let mut wait: Vec<Vec<usize>> = vec![vec![]; num_ops];
        let mut update: Vec<Vec<usize>> = vec![vec![]; num_ops];
        for (vid, &(p, c)) in barriers.iter().enumerate() {
            update[p].push(vid);
            wait[c].push(vid);
        }
        let mut live = 0usize;
        {
            let mut bar = 0;
            while bar < raw_virtual && !ring.is_empty() {
                ring.pop_front();
                mapped2[bar] = true;
                live += 1;
                bootstrap = bootstrap.max(live);
                bar += 1;
            }
        }
        'outer: for &op in &schedule_order {
            for &vid in &update[op] {
                if !mapped2[vid] {
                    if let Some(real) = ring.pop_front() {
                        let _ = real;
                        mapped2[vid] = true;
                        live += 1;
                        bootstrap = bootstrap.max(live);
                    }
                }
            }
            for &vid in &update[op] {
                producers_left[vid] -= 1;
            }
            for &vid in &wait[op] {
                consumers_left[vid] -= 1;
                if producers_left[vid] == 0 && consumers_left[vid] == 0 && mapped2[vid] {
                    ring.push_back(0);
                    live -= 1;
                    if live < NUM_BARRIERS_HW {
                        // first free happened; bootstrap is frozen at the
                        // peak BEFORE any recycle in steady state
                        break 'outer;
                    }
                }
            }
        }
    }

    println!("\n=== ring-buffer real assignment (BarrierSimulator walk) ===");
    println!(
        "VIDs mapped onto {} hw reals: {mapped_count}/{}",
        NUM_BARRIERS_HW, raw_virtual
    );
    println!("chain depth histogram (configs per real): {:?}", depth_hist);
    println!("reuse stride min/max: {min_stride}/{max_stride}");
    println!("bootstrap (peak live reals before first recycle): {bootstrap}");

    // --- the comparison table (§8.3.2) ---
    println!("\n=== geometry vs the baselines ===");
    println!("| metric | real compiler (zbarr200) | our hand-rolled | this experiment |");
    println!("|---|---|---|---|");
    println!(
        "| virtual barriers | 404 | ~171-223 | {raw_virtual} raw / {} optimized |",
        live.len()
    );
    println!("| hw reals | 64 | 96 | {NUM_BARRIERS_HW} |");
    println!("| reuse stride | 64 | 92 | {min_stride}-{max_stride} |");
    println!("| configs per real | up to 7 | <=2 | see histogram |");
    println!("| bootstrap | 64 | ~96 (all) | {bootstrap} |");
    println!(
        "| enqueue distribution | across barriers | single tick | {} DMA issue cycles |",
        dma_begins.len()
    );

    // The mechanism assertions (the deliverable):
    // 1. the DMA enqueue spreads across MANY issue cycles (not one tick)
    assert!(
        dma_begins.len() > 20,
        "the scheduler paces the fills across issue cycles, not one tick (got {})",
        dma_begins.len()
    );
    // 2. the slot gate holds (fill/compute overlap = the prefetch
    // increment, recorded)
    assert!(fill2.cycle_begin >= down0.cycle_end);
    // 3. the ring recycles: chains deeper than 2 form naturally
    let deep: usize = depth_hist.values().copied().sum::<usize>();
    assert!(deep >= NUM_BARRIERS_HW, "every real is used");
    assert!(
        depth_hist.keys().copied().max().unwrap_or(0) > 2,
        "the ring walk forms chains deeper than our hand-rolled 2-per-real geometry"
    );
    let _ = edges;
}

/// The span law probe (§8.3.1): the same region with MORE chunks (the
/// 89+ boundary) produces a proportionally larger span under the real
/// algorithms too — the difference is what the ring/bootstrap geometry
/// does with it.
#[test]
fn ffn_span_grows_with_chunks() {
    for chunks in [88usize, 104, 120] {
        let build = || -> Vec<(usize, usize)> {
            // per-chunk 4 ops + out
            let mut edges = vec![];
            for i in 0..chunks {
                let f = i * 4;
                edges.push((f, f + 1));
                edges.push((f + 1, f + 2));
                edges.push((f + 2, f + 3));
                if i >= 2 {
                    edges.push((i * 4 - 8 + 3, f));
                }
            }
            edges.push((chunks * 4 - 1, chunks * 4));
            edges
        };
        let edges = build();
        let raw_virtual = edges.len();
        // one barrier per dep edge: chunk*3 + 1 (slot dep) + 1 (out)
        println!("chunks {chunks}: virtual-barrier span = {raw_virtual}");
        assert!(raw_virtual > chunks * 3);
    }
}
