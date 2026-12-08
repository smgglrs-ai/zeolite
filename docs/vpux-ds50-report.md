# MILE-50 — the layer-0 mask-chain root (the OV `boolean` import) and the exposure of the scheduler-fidelity layer

**Session**: stage52-ds50 (solo, Dec 8). **Mission**: the layer-0
attention-mask chain (the 30 pre-split mismatches), the two barrier +1
deficits, the tail, and the convergence toward `vpux-diff` IDENTICAL.

## (a) THE ROOT (with citations) — the mask chain was an IMPORT bug, not a pass bug

### The chain of evidence (every dump fresh this session)

| step | finding | evidence |
|---|---|---|
| 1 | the 30 mismatches reproduce at BT78 with the CURRENT tree (30, first at 192, the [192..282]+[725..766] band) | ds50-bt78 dump + scripts/ds46-task-order-diff.py |
| 2 | the divergence is ALREADY fully formed at ConvertAsyncOpsToTasks exit (BT51): ours [.., Add, SDPA, k, Add_1, v, Cat2, **And.in1**, Cat3, AndSW, ..] vs ref [.., Add, **And_DMA**, SDPA, k, Add_1, v, Cat2, AndSW, Cat3, ..] | our ds50-bt51 dump vs the fresh ref ConvertAsyncOpsToTasks-AFTER dump (ds50-cat-AFTER.ir) |
| 3 | the ref's pre-tail graph (BEFORE TileActShaveKernelTask) has the And copies LATE (adjacent to the And SW, inserted by AdjustMemorySpaceForSHVOps) — the EARLY position is created INSIDE the tail by `FeasibleAllocationPass::updateAsyncExecuteOpPosition` (feasible_allocation.cpp:314-340: the async.execute ops are REORDERED into the list-scheduler's start-time order) | ds50-ttsk-BEFORE.ir + the ref source |
| 4 | at the ConvertAsyncOpsToTasks ENTRY both sides' async.execute ops carry cycleBegin/End; **the schedules match cycle-for-cycle EXCEPT the mask DMA: ref cb=19286555 (starts with the Add DPU), ours cb=19288003 (after Add_1.rope)** | scripts/ds50-sched-diff.py over ds50-catb-BEFORE.ir vs our ds50-bt49 dump |
| 5 | the mask DMA's token deps: ref `{constDMA, Multiply_1}` vs ours `{constDMA, Add_1.rope}` — both extra deps are MEMORY CONTROL EDGES (feasible_allocation.cpp:827-835 `insertMemoryControlEdges` — the CMX range-overlap edges of ControlEdgeGenerator) | the dep lists in both CAT-entry dumps |
| 6 | **the mask DMA's CMX output buffer: ref [101376, 102527] (1152 B), ours [1419008, 1419151] (144 B!)** — different address AND 8x different SIZE | the ref's `VPURT.DeclareBuffer <CMX_NN> [0] <101376> -> memref<1x1x1x1152xi8>` vs our ZEOLITE_DS50_CE_TRACE `ce-res op=24 BitwiseAnd.input-1-CMX [1419008,1419151]` |
| 7 | the SIZE difference is the element type: the ref's mask chain is **i8** end-to-end; ours was **I1** (a packed 1-bit type) | the ref's ConvertIEToVPUNCE.BEFORE: `const.Declare tensor<1x1x1x1152xi8>`, `IE.BitwiseAnd(i8, i8)`, `IE.Convert{dstElemType=f16}` (the BitwiseAnd_1→f16 bridge exists in the ref too); our BT51 dump: `Declare@...le/LessEqual [1,1,1,1152]|...|I1|DDR` |

### THE ROOT, cited

**IE.cpp:646-647** — `case ov::element::Type_t::boolean: return
getBool8Type(ctx);` and **utils/types.cpp:142-146** —
`getBool8Type` returns `mlir::IntegerType::get(ctx, 8,
IntegerType::Signless)` with the comment "Signless 8-bit integer use
for BOOL, to distinguish it from U8". The reference imports every
BOOL-precision OV port as a **one-byte-per-element signless i8** from
the very front of the pipeline. Our `frontend/ir_ext.rs:227` lowered
`ElemType::Boolean => IrElem::I1` — a packed 1-bit type — while our
OWN buffer-size path (`expected_buffer_size`, ir_ext.rs:68-77) already
documented and implemented "boolean is ONE BYTE per element". The type
lowering disagreed with the buffer-size path; the .bin side was right,
the IR side was wrong.

**THE FIX** (commit 1): `ElemType::Boolean => IrElem::I8` — 13 lines
with the citation. The mask chain now carries 1152-B i8 buffers like
the reference.

### What the fix exposed (the honest next layer)

With the tiny 144-B I1 buffers, the mask DMA's CMX overlaps were
benign and the schedule difference stayed LOCAL (the 30-mismatch
band). With the CORRECT 1152-B buffers, the divergence moves
downstream and AMPLIFIES:

1. **The scan/address divergence**: our feasible scan places the mask
   DMA's output at [1420032,1421183] where the ref places it at
   [101376,102527] — the heavily-reused per-layer region. The address
   is a function of the step-2 list-schedule order + the scan's
   free-list state, so this is the **FeasibleMemoryScheduler fidelity
   surface** (feasible_memory_scheduler.cpp, 2500 l + control edges +
   spilling): our step-2 schedule must match the ref's op-for-op for
   the addresses to converge. The wrong overlap partner (Add_1.rope vs
   Multiply_1) follows directly.
2. **Spilling**: the correctly-sized mask buffers push OUR scan over
   the CMX budget → the (translated) spilling machinery fires: **131
   spill write/read DMA tasks + 132 spill barriers** where the
   reference's allocation fits. This is the ENTIRE +131-NNDMA task
   population delta post-fix.
3. **One extra SW**: a `Reshape_12.converted_to_i8`-class precision
   bridge (the ref's chain converts at the IE.Convert{dstElemType=f16}
   site; ours adds an i8 bridge op) — a small precision-propagation
   delta.
4. The two barrier +1 deficits (BarrierOptimization merge,
   WlmLegalizeSplitGraphToPages removal) are NOT converged — they are
   now submerged in the +132 spill-barrier mass and cannot be
   independently resolved until the scheduler surface lands.

## (b) THE LEDGER, before → after

| row | ds49 (before) | ds50 (after the fix) | reference |
|---|---|---|---|
| blob bytes | 1530471000 | **1530529552** (two runs, sha 3eecd224…6486) | 1530478744 |
| blob gap | +7744 | **+50808** | 0 |
| DIFF sections (of 158) | 13 | **21** (docs/data/census/ds50-blob-diff.txt) | 0 |
| pre-split tasks | 17073 = 17073 | **17205 vs 17073** (+131 NNDMA spill + 1 SW) | 17073 |
| pre-split kind mismatches | 30 (first at 192) | population diverges (positional compare not meaningful until the population converges) | 0 |
| mask DMA cb | 19288003 | 19288003 (the schedule root is the scan, not the type — see (a)) | 19286555 |
| mask DMA CMX range | [1419008,1419151] (144 B) | **[1420032,1421183] (1152 B — the SIZE now matches)** | [101376,102527] (1152 B) |
| barrier records | 6608 (+2) | **6738 (+132, the spill barriers)** | 6606 |

The blob gap WIDENED — honestly recorded. The fix is a true 1:1
correction (the reference's own IE-level IR is the arbiter); the
widening is the exposure of the scheduler-fidelity layer that the
144-B buffers were masking. The corpus byte gates are unaffected (no
corpus model carries BOOL-typed tensors on any blob-visible path).

## (c) THE DIFF STATE — NOT IDENTICAL, and the remainder now decomposed to ONE named surface

`vpux-diff` 1530529552 vs 1530478744, **21 DIFF sections**
(docs/data/census/ds50-blob-diff.txt): Constant (+18432 B — the i8
mask consts), shave.params (+192), managedBarrier (+3168 B = +132
records), task.shave.range (+40), task.shave.invocation (+96),
task.dpu.invariant/variant (payload), task.dma.0.0 (+17700 B),
task.dma.0.1 (+11648), program.workItem (−6848), program.bootstrap,
program.mapped_inference, and the rela symtabs
(dma.0.0/dma.0.1/workItem/shave.range/shave.invocation/shave.params).

The remainder is **the FeasibleMemoryScheduler fidelity surface**,
entered at `src/vpux/core/feasible_memory_scheduler.rs` +
`allocation_info.rs` (`run_linear_scan` /
`update_scheduled_ops_resources_for_control_edge`) +
`control_edge_generator.rs`:

- the step-2 list schedule must match the ref's op-for-op (the
  ready-heap tie-break is the async-deps INDEX = the wrap-time IR
  order — `compareHeapOrderWhenCycleMatch`, feasible_memory_
  scheduler.cpp:116-143);
- the linear scan's address assignment (the free-list reuse policy)
  must place the mask buffers in the ref's per-layer region;
- the control-edge partner set then converges (Multiply_1, not
  Add_1.rope) → the mask DMA's cb → the task order → the 30-mismatch
  band → the barrier cascade → the tail payloads.

**The instruments for that session are in place** (commit 2):
`ZEOLITE_DS50_CE_TRACE` (the control-edge input table + edge set),
`scripts/ds50-sched-diff.py` (the order/cycle/deps diff at the CAT
entry), `scripts/ds50-cat-diff.py` (the BT51 task diff),
`scripts/ds50-ce-replay.py` (the Python replay scaffold — the io
resolution through async block args + SubView chains is its recorded
follow-up), and the fresh reference dumps
(~/.cache/zeolite/refdump/ds-ie/: ds50-cat-AFTER, ds50-catb-BEFORE,
ds50-ttsk-BEFORE — the ref's own schedule attrs at the CAT entry are
the oracle). A NEGATIVE result recorded: the reference's own scheduler
TRACE is unreachable without rebuilding npu_compiler with
BUILD_LOG_LEVEL=6 (the vpux Logger compiles trace entries out —
vpux_utils logger.hpp `#if BUILD_LOG_LEVEL >= 6`; scripts/
ds50-ref-trace.sh documents the attempt).

## (d) SUMMARY

The layer-0 attention-mask chain's root is FOUND, cited and FIXED: the
OV `boolean` precision imports as Bool8 — a signless 8-bit integer
(IE.cpp:646-647, types.cpp:142-146) — and our frontend lowered it to a
packed 1-bit I1, shrinking every mask buffer 8x, moving the mask DMAs'
CMX ranges and their feasible-scheduler control edges, and with them
the pre-split task order (the 30 mismatches). The fix is confirmed at
three reference boundaries and gated green (1342/0 tests, deterministic
LLM walk, the blob sha gates, fmt). THE GATE DID NOT CLOSE: the fix
exposes the next layer — the FeasibleMemoryScheduler's scan/schedule
fidelity (our mask buffer lands at 1420032 vs the ref's 101376; ours
spills 131 DMAs where the ref fits) — which owns the remaining task
order, the barrier +132 (submerging the two +1 deficits), and the tail
payloads. That surface is the next session's entry point, with the
diff harness and the reference's own schedule attrs already staged.

GATES: cargo test --release **1342/0** (the five corpus byte gates
GREEN); the LLM walk deterministic (two fresh runs, sha256
3eecd224734233d609550f4992f670e60d2d88f74ea06e50046fc8f91bda6486);
`zeolite blob` sha256
795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
EXACT (twice, fresh paths); fmt clean.
