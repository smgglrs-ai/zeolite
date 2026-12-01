# vpux stage30-mnist5 — ROOT 1 (the scheduler's round structure) CLOSED with all eleven golden CMX offsets reproduced; ROOT 2 (the barrier task order) driven to the golden's exact task order, barrier wiring, and a byte-identical managedBarrier table; THE METHOD: the reference compiler driven at LOG_TRACE as the ground truth (2026-12-01, branch stage30-mnist5)

The mission: close mnist-12's two final roots to byte-identical. Three
increments landed (each committed green); the blob went
86000-with-11-diffs → 86000-with-7-diffs → 86000-with-6-diffs, with
every diff now precisely attributed. The compile-perf gate IMPROVED to
0.217 (27.95 ms median vs the reference's 129 ms).

## (a) THE ROUND-STRUCTURE TRACE + FIX (ROOT 1 — CLOSED)

### The method: the reference as an oracle at LOG_TRACE

The stage29 ledger's blocker ("I could not derive the round structure
analytically") was dissolved by driving the REAL compiler (the pinned
developer build, `scripts/vpux-refdump.sh`'s staging) with
`--options 'LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'`
(BUILD_LOG_LEVEL=LOG_TRACE is compiled into the developer build; the
first form sets the global logger, the second the per-pass config).
The 6,825-line trace pins every scheduler round, cycle interval,
buffer set, allocation mark, and the FINAL dep list — the ground
truth this session translated against (`/tmp/opencode/mnist5/trace.log`).

### The round structure (the reference's own trace, verified member-for-member)

The pass runs the scheduler TWICE (feasible_allocation.cpp:699-761):

1. **Run 1** — the initial schedule: round 1 schedules conv1 with its
   three data-op deps (the ConvertDMA, the zero-pad, the conv1-w DMA);
   rounds 2-5 schedule pool1/conv2/pool2/fc as their deps complete;
   the DMA chain (0→1→2) and the memory edges are NOT yet present.
2. **linearizeScheduledComputeOps** — serial deps between consecutive
   same-executor compute ops (all redundant on this graph — persists
   into the control edges anyway).
3. **PrefetchDataOps::enableDataOpPrefetching** — the two-FIFO DMA
   rescheduling (the root data ops on the prefetch FIFO, the rest on
   the compute FIFO), `createDataOpPipeline` merging them, a second
   cycle scheduling with the order DEFINED, `getNewOrder`, and the IR
   REORDER: the weight DMAs (conv2-w, fc-w) move BEFORE conv1.
4. **The deps regeneration** (the re-indexed IR).
5. **Run 2** — the final schedule + THE FINAL SCAN. Its round 1 is the
   load-bearing piece: the scheduler's OWN prefetch
   (`getPrefetchCandidates`' IR gate `dataOp <= lastScheduledOp`)
   pulls conv2-w (idx 3) and fc-w (idx 4) into round 1 because the
   PrefetchDataOps reorder placed them before conv1 (idx 5) — making
   round 1's `sortUsedBuffers` order **[conv1-in (deg 2 — two producer
   DMAs), conv1-out (25600), conv2-w (7680), fc-w (5888), conv1-w
   (1792)]** — the fresh order no analytic sort reproduces (the
   stage29 wall).
6. The liveness reuse: `freeMemoryResources` (erase_user == 0 →
   markAsDead → freeDeadRanges) + the per-round best-fit over the
   partitioner's gap list (with `free()`'s prepend/append merging —
   the adjacent-gap non-coalescing is load-bearing: pool2-out lands at
   138240 because the freed conv1-in tail + conv2-w hole merge into
   one 32768-byte gap while the conv2-out tail stays a separate
   18432-byte gap — the smaller one wins).

ALL ELEVEN golden offsets now reproduce:
```
conv1-in @98304  conv1-out @131072  conv1-w @162560  (the 5888 tail after fc-w)
conv2-w @123392  (the EXACT-FIT 7680 alignment hole)  fc-w @156672
pool1-out @98304 (the dead conv1-in slot)  conv2-out @131072 (the dead conv1-out slot)
pool2-out @138240  fc-out @138752  sink-f16 @98304  sink-f32 @98368
```

### The implementation (three modules + the driver)

- **`core/feasible_memory_scheduler.rs` reworked**: the scheduler owns
  the `LinearScan<ValueId, LinearScanHandler>` exactly as the C++ does
  (`_scan`); `sortAndAllocateBuffers` per round in `sortUsedBuffers`
  order (degree = Σ out-degree of the buffer's producing ops, then
  size DESC, then the defining op's IR position); `canAllocBuffers`
  via `scan.can_alloc`; the prefetch arms
  (getPrefetchCandidates/getPrefetchInfo/executePrefetch with the
  barrier-limit gate); `freeMemoryResources` → `erase_user` →
  `freeDeadRanges`. The model trait moved to ValueId buffers +
  exec-op/IR-position queries.
- **`core/prefetch_data_ops.rs` NEW** (the 537-l PrefetchDataOps 1:1):
  the CycleInfo FIFOs, schedulePrefetchDMA's stall accounting,
  createDataOpPipeline's reverse merge, the second
  performCycleScheduling, getNewOrder's interleave, reorderToPrefetch.
- **`backend/vpux_ip/feasible_allocation.rs` rewritten** as the full
  driver: the IR model (executor attrs, the DMA channel queue ids via
  getChannelType, cycleCost, is_input_dma, the out-degree-0 output
  set), run 1 → linearize → PrefetchDataOps (reorder + re-index) →
  run 2 → the spill-ops assert → updateAsyncExecuteOpPosition →
  assignCyclesToExecOps → the control edges over the final scan's
  resource ranges (updateScheduledOpsResourcesForControlEdge +
  generateControlEdges) → insertScheduleOrderDepsForExecutor (dmaCount
  == 1) → updateTokenDependencies → updateCycleAfterAllSchedule
  Optimizations (the per-queue FIFO replay; the queue_index-after-sort
  bug was found via a replay-stall trace) → the final IR reorder →
  the MemRefAllocRewrite/AllocRewrite for BOTH memref.alloc and
  VPURT.Alloc.

### The three substrate bugs the gates + trace caught

1. **AliasesInfo missed the NCEClusterTask MultiViewOpInterface arm**
   (getViewSource = getLayerViewSource = the i-th output-side
   operand): without it every NCE-produced buffer lost its NCE
   consumer in the liveness (the async.value → block-arg chain roots
   at the NCE result, which was its own root) — conv1-out was freed
   while pool1 still read it.
2. **get_layer_outputs/get_inputs_sanitized missed the NCE arms**: the
   generic leading-buffer split (getLastMemRefPosition) + the
   parent-output sanitizer (utils.cpp:3182-3212 — parent_output is
   removed from the inputs unless it coincides with input/weights).
3. **The recorded input-chain divergence's dead allocs** (our IR
   carries 9 unfused weight-piece allocs the reference's IR does not):
   allocated past the scan after the schedule (any address — the
   emitter drops unreferenced DeclareBuffers; byte-proven by the
   stage29 blob's identical buffer.CMX_NN.0).

## (b) THE TASK-ORDER FIX (ROOT 2 — the order, wiring, and managedBarrier CLOSED)

With the deps now the reference's own (verified against the trace's
final dep list: the memory edges incl. 6→8/6→9/7→10/7→11 + the DMA
chain 0→1→2→3→4 + 10→12), three tail bugs surfaced:

1. **get_task_queue_type/get_executor_kind missed the DMATypeOp
   family** (ConvertDMA/PermuteDMA/GatherDMA/... fell to the UNKNOWN
   fallback): the ConvertDMA sat on an UNKNOWN queue, so
   AddStartBarrier's first-non-fetch DMA on P0/DDR was the ZEROPAD —
   which now waits the ConvertDMA's barrier (the new chain edge) —
   firing the consuming-SyncDMA arm: one extra DMA task + 2 extra
   barriers. With the family in both arms: first_dma = the ConvertDMA
   (no waits) → ONE sync DMA, the reference's own form.
2. **orderExecutionTasksAndBarriers collected one front-scan per
   outer iteration** instead of findReadyOpsFromTaskOpQueues's INNER
   while (one multi-pass BATCH, processed only between batches): our
   form let conv1 become ready mid-batch and slip ahead of the
   barrier-less fcw — the [conv2w, conv1, fcw] vs [conv2w, fcw, conv1]
   transposition. Fixed to the batch form; the task order is now the
   golden's exact
   `[fetch0, fetch1, sync, ConvertDMA, zeropad, conv1w, conv2w, fcw,
   conv1, pool1, conv2, pool2, fc, out16, SHV, out]` — pinned by the
   new BARRIER WIRING probe in mnist4_tail_task_order_trace (the
   wiring matches the reference's post-WlmSplit dump barrier for
   barrier).
3. **The work-item/enqueue model**: the DMA lists are PER FIFO with
   enqueue-op boundaries (the CMX queue's out16/out stay ONE list
   across the interleaved SHV — add_enqueue_ops' lastDmaWithNoEnqueue
   runs), and the managed barrier's (work_item_idx, enqueue_count)
   counts ENQUEUE RUNS not tasks (the reference's own AddEnqueueOps
   trace: one run for the 5 DPU tasks + one for the ActKernel = (2,2)).
   **program.managedBarrier is now BYTE-IDENTICAL.**

## (c) THE mnist vpux-diff output (the honest ledger)

```
DIFFER: a=86000 bytes b=86000 bytes, first divergence at file offset 15624
  [ 3] MetadataSection        DIFF +11168 (8 zero bytes vs the golden's
                                "Plus214_Output_0" name string)
  [ 4] buffer.Constant        DIFF 12613 B (the KG word-0 f32s + the
                                compressed-weight band — NOT allocation:
                                the pointers now match; the weights-
                                compression encoding is its own root)
  [10] task.shave.invocation  DIFF +65    (the barrier mask word)
  [11] task.dpu.invariant     DIFF 9 B    (the mask/pad words)
  [12] task.dpu.variant       DIFF +676   (the mask word)
  [13] task.dma.0.0           DIFF +1140  (the barrier cfg word)
  OK (byte-identical): EVERYTHING ELSE — all sizes, both symtabs, the
  strtab, .symstrtab, shave.text/data/params/runtime, both task ranges,
  PlatformInfo, workItem, bootstrap, both notes, mapped_inference,
  nnrt_config, perf, compiler.hash, compatibility_string, both io
  sections, metadata.cmx, buffer.DDR.0, buffer.CMX_NN.0, both io
  symtabs, rela.shave.params, the range/invocation relas,
  rela.task.dma.0.1 + its io rela, the three program relas, AND
  program.managedBarrier (the stage30 closure)
```

### The remaining root (precisely characterized for the next session)

**The barrier REAL-ID permutation.** Our ConfigureBarrier ids:
start=6, conv1w-B=5, conv1-B=4, conv2w-B=3, conv2-B=2, fcw-B=1,
fc-B=0 (+ out16-B=9, SHV-B, finishing=8). The golden's (decoded from
the DPU pads): start=7, conv1w-B=6, conv1-B=5, conv2w-B=4, conv2-B=3,
fcw-B=2, fc-B=1 — OUR WHOLE PAGE-0 RUN IS ONE LOWER. The
managedBarrier table is byte-identical (the multiset of configs
matches), so this is purely the ASSIGNMENT ORDER inside
AssignPhysicalBarriers' `simulate_barriers_for_wlm_page_approach`
(the reversed-within-page PID assignment): the golden's page-0
reversal covers EIGHT barriers (start at 7 ⇒ one more barrier sits at
or after start in the reversal — our out16-B landed in the 9-slot
while the golden's page-0 set likely includes it at id 0). Two
smaller notes for that session:
- the DPU pads: `task_sections.rs` still passes the PINNED
  `deprecated_pad: 0x401`; the rule is `reduceWaitMaskTo8bit` over the
  wait mask (workload_dpu_gen.rs:1445-1470 has it, pinned against the
  oracle convs) — with the golden's ids the mnist pads decode
  EXACTLY (inv0 → 0x4001 = waits id 6, inv1 → 0x2001, inv2 → 0x1001).
  Switch the emitter to the reduce rule TOGETHER with the id fix (the
  m4/rope pads are byte-green under the pinned 0x401 — their wait
  masks reduce to 0x401-class; re-verify).
- the MetadataSection name words and the buffer.Constant
  compressed-data band are PRE-EXISTING roots misattributed to the
  allocation in the stage29 ledger (the pointer words now match and
  both remain) — the weights-compression encoding (the KG word-0 f32
  fold + the sparsity-compressed band) and the net-descriptor name
  registration are their own work items.

## (d) Compile perf

**27.95 ms median** (7 runs, the m4 protocol) vs the reference's own
0.129 s = **ratio 0.217 — the one-sided ≤ 1.2 gate PASSES** (improved
from stage29's 0.352 — the two-run scheduler is cheaper than it looks).

## Gates

- m4 + rope FULL-BLOB BYTE GATES IDENTICAL (re-verified after every
  increment — the queue-type and batch-form fixes were both caught by
  the mnist diff, the alias/NCE fixes by the offsets).
- The mnist boundary gate (vpux_gate_check) green; all 962 tests
  green; fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens untouched; every cargo invocation through
  scripts/build-sem.sh.
