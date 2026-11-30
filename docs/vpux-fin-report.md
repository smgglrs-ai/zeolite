# vpux backend finalization — FuseLastCopy + the FetchDMA placeholders + ShaveCodeGen (2026-11-30, branch stage25-fin)

The FIN session: the three named owners between the ncebuf/wave-12
state and the byte gate. **FuseLastCopy** (the +1-barrier regression),
**AddPlaceholderFetchDMAsPWLM + ResolveWLMTaskLocation** (the wave-12
fetch placeholders), and **ShaveCodeGen corpus-scoped** (the shave
params emitter + the honest kernel-bytes boundary). All suites green
(811 lib tests + every integration suite), fmt, `zeolite blob` sha256
795525b2…c96 unchanged, goldens untouched.

## (a) Per-item status (with citations)

### 1. FuseLastCopy — TRANSLATED 1:1, corpus-scoped
(`backend/vpux_ip/fuse_last_copy.rs`, fuse_last_copy.cpp 343 l)

The full decision tree: the same-memory-space gate (:51-56), the
defining-op gate (:58-62), the single-root gate (:64-72), the
alloc-root gate (:74-80, isBufAllocOp = utils/analysis.cpp:52-69 —
the substrate's memref.alloc), the multi-output detection (:82-96,
its clone arm :98-125 LOUD), the compact-stride gate (:135-147, dense
by construction on this substrate), **the typeCast-chain arm
(:149-264) with the GenericReshape replay TRANSLATED** — the m4 chain
carries [kernel → Copy(CMX→DDR scratch) → GenericReshape → Copy(→arg)]
and the reference's `replaceCastWith<GenericReshape>` (:179-183) is
replayed over the output buffer — the use reassignment (:266-273), and
the erase tail (:275-293). The AliasesInfo corpus model: a Copy's
result aliases its output_buff; the destination-style compute-op class
(the gqa-rot chains) is a **NAMED GAP** (see (e)).

**THE +1-BARRIER REGRESSION IS RESOLVED**: rope returns to the
golden's 4-entry program.managedBarrier table — **BYTE-IDENTICAL**
(the wave-11 gate restored in full), program.bootstrap BYTE-IDENTICAL,
the fused result DMA lands on the CMX channel with the golden's cfg
(BFFF, in-order first-on-queue) and masks (prod 1 / cons 2), and the
scratch StaticAlloc dies before StaticAllocationDDR ever sees it.

### 2. The FetchDMA placeholders — TRANSLATED (pass + location model + emitter)
(`backend/vpux_ip/add_placeholder_fetch_dmas_pwlm.rs` +
`elf_out/task_locations.rs` + the task_sections expansion)

- **The pass** (add_placeholder_fetch_dmas_pwlm.cpp 481 l): the
  first-2-groups arm (:139-149/:247-257) — one placeholder
  VPURT.Task(VPUIP.FetchDMA(dummy DDR, dummy CMX_NN)) per execution
  group at the DDR queue head (realizePlannedInsertions :169-173
  "always first in the list"), no barrier operands; the ≥3-groups
  barrier-wiring arms LOUD (the corpus queues pack into one group).
  The ExecutionGroupAnalysis budget packing (constraint/2 per group)
  is the already-translated core analysis.
- **THE WAVE-12 DECODE'S ORD-BIT PUZZLE OWNED**: the fetch descriptors
  are out-of-order even at the queue head because UnrollFetchTaskOps
  hardcodes `is_out_of_order = true` (unroll_fetch_task_ops.cpp:113:
  `true, true, false`) — NOT the OOO pass. The expansion (one
  FetchTaskOp per group → the primary + secondary list fetches, width
  = entryCount × binaryTaskSize) is the emitter's cited downstream.
- **ResolveWLMTaskLocation 1:1** (resolve_WLM_task_locations.cpp 138
  l → `task_locations.rs`): the per-tile offset tracker over the
  fixed type order (invariant → variant → range → invocation), the
  EARLY-RETURN for absent types (:100-102 — why rope's range window
  starts at the region base while conv's starts at +0xC800), the
  window = groupSize×2 slots, and the slot = groupCtr +
  (groupSize − opsInGroup) + taskCtr ping-pong form. **Byte-proven on
  all three goldens** (rope 0x402040d8/0x402051a0, m4
  0x402066a0/0x4020cb20, conv 0x402108d8/0x402119a0 — the
  `the_golden_slot_arithmetic` unit test). The region base:
  `program.metadata.cmx` = 0x40203C00 (the golden symtab value).
- **Two 1:1 bug fixes the fetch insertion forced**
  (core/barrier_info.rs): FetchDMAOp carries DMATypeOpInterface
  (ops.td:2698-2712) — it joins the DMA queue-type match arms
  (get_task_queue_type) and get_executor_kind (DMA_NN); without the
  latter the enqueue rule poisoned the start barrier
  (managedBarrier[0] became wi=0/enq=6).
- **THE GOLDEN'S LIST FORM REPRODUCED**: rope task.dma.0.0 = 6
  descriptors [Fetch(40→0x402040d8), Fetch(96→0x402051a0),
  SyncDMA(EFFF — the ord bit now the golden's), input(512, cons 8),
  cos(256), sin(256, prod 4)] — every width/cfg/mask/pad EXACT; the
  relas are the golden's own set (the fetch srcs at 0x28/0x108 rela'd
  to the task sections, the link chain, the io srcs at
  0x2c8/0x3a8/0x488); the SHV work item's desc_ptr = 0x402051a0 (the
  invocation location, DIRECT — the golden's form); the
  mapped-inference counts ALL equal the golden's (ddr 6 / cmx 1 /
  ranges 1 / invos 1 / barriers 4 / wis 3 / final_barrier 3).
  m4: the SHV-form fetch pair (40/96 — our compute task is the SW
  kernel; the golden's 352/224 DPU pair is the round-3 NCE-conversion
  composition gap, NAMED).

### 3. ShaveCodeGen — corpus-scoped, the honest boundary
(`shave_codegen/` — mod.rs + shave_params.rs)

- **The characterization**: the reference's ShaveCodeGen is TWO
  surfaces — the on-the-fly compilation pipeline (19 members,
  conversion/pipelines.cpp:131-170, gated on enableShaveCodeGen =
  **false** in the golden config — an executable no-op proof) and the
  precompiled-kernel delivery path the goldens actually carry:
  ShaveBinaryResources (act_kernels/shave_binary_resources.cpp) — the
  linked-in `act_shave_kernels_lib`/`rt_kernel_lib` object libraries
  built by the EXTERNAL SHAVE toolchain at compiler BUILD time, read
  through ELF::getKernelELF into shave.text/.data (declare_kernel_
  text.cpp:14-20) and shave.runtime.
- **THE HONEST BOUNDARY (the VPUNN treatment)**: the shave.text /
  shave.data / shave.runtime BYTES (rope: text 0x11b0 with code_size
  0x1130, data 0x80, runtime 0x2372) are only producible by the closed
  shave toolchain. The delivery mechanism is translated; the byte
  producer is not. code_size stays 0 on our chain with the boundary
  named at the gate.
- **THE TRANSLATED SURFACE — shave.params** (sw_kernel_rewriter.cpp
  :44-120 + common_types.h:102-117): the packed 40-B
  sw_params::MemRefData array (dataAddr/isStatic/numDims/dimsAddr/
  stridesAddr/dataType/dimsOrder/location — the NN_* enums mapped),
  the 8-B separator word, the per-group dims arrays (i32, the memShape
  REVERSED — insertBinaryDimsIntoVector) and strides arrays (i64 in
  bits), the release-descriptor tail, and the 8 self-relative
  relocations. **Gated against the golden rope (488 B)**: the four
  memref headers field-for-field, the dims arrays EXACT
  ([256,1,1,1]/[128,1,1,1]×2/[256,1,1,1]), and the relocation
  addend table EXACTLY the golden's own (168/216/184/248/200/280/312/
  328). Two named residuals: the dataAddr CMX-workspace words (the
  FeasibleAllocation lineage — the same owner as the io-copy dsts) and
  the strides normalization rule (the golden's [16,8,8,8] on the
  cos/sin tables vs the compact model — insertBinaryStridesIntoVector's
  rule is the open decode).

## (b) The section ledger final state (rope unless named)

| golden section | status after this session |
|---|---|
| program.managedBarrier | **BYTE-IDENTICAL (restored)** — the +1 regression resolved by FuseLastCopy |
| program.bootstrap | **BYTE-IDENTICAL (restored)** |
| note.MIVersion / LoaderABI / PlatformInfo / compat / compiler.hash | BYTE-IDENTICAL (wave 12) |
| perf.metrics | form-exact (the tick/activity derivation — unchanged) |
| task.dma.0.0 (rope) | **FORM-EXACT, 6/6 descriptors** — the fetch pair EXACT (widths/dsts/cfg), the SyncDMA ord bit RESOLVED, every mask EXACT; the io-copy dst words the ONE named residual (the CMX workspace — FeasibleAllocation) |
| task.dma.0.1 (rope) | **FORM-EXACT** — the FUSED result DMA: cfg/width/masks EXACT, the dst rela io.NetworkOutput.0 (the output-arg symbol model fixed); the src word the same CMX-workspace residual |
| program.workItem | 3 entries, the SHV wi desc_ptr = 0x402051a0 **EXACT**; the DMA wis' list relas exact |
| program.mapped_inference | **every count EQUALS the golden's** (6/1/1/1/4/3/3) |
| task.shave.range/invocation | form-exact; the masks now EXACT (the +1 shift resolved); code_size the ShaveCodeGen boundary |
| shave.params | **the header array + dims arrays + rela table EXACT**; dataAddr + the strides normalization named |
| shave.text/data/runtime | THE HONEST BOUNDARY (the external shave toolchain) |
| task.dpu.* (m4) | UPSTREAM (the round-3 NCE conversion — our m4 compute is the SW form) |

## (c) THE BYTE GATE — the final divergence ledger

The full-blob emission remains **composition-blocked** — the
end-to-end ELF container for OUR chain needs the MetadataSection /
io.Network* payload emitters and the ELF symtab/rela finalization
(the wave-12 remainder queue). `zeolite vpux-diff` against the goldens
is therefore not yet runnable; the honest deliverable is this ledger.
**Every non-composition delta on the rope task sections is now closed
or named**: the remaining owners are (1) the CMX workspace allocation
(the io-copy dst words + the params dataAddr — FeasibleAllocation's
CMX placement), (2) the m4 DPU form (the round-3 NCE conversion), (3)
the shave kernel bytes (the external toolchain boundary), (4) the
strides normalization decode, (5) the MetadataSection/io payloads +
ELF finalization.

## (d) Compile-perf numbers

Not reached per the gate protocol (vpux-perf.sh's compare mode needs
the byte-identical blobs). For the record: the full rope chain (IE
import → VPU DefaultHW prefix → bufferize → the 91-member tail with
the fusion + the fetch insertion) + the section emission measures
**~0.81 ms median** (release, 3 runs: 817/802/826 µs) — the emission
path is O(tasks) with no perf concern.

## (e) What remains (the named queue)

- the destination-style aliasing class in FuseLastCopy (the gqa-rot
  chains root through SW.Kernel results — the reference fuses them;
  the substrate's async wrapper produces a self-referencing exec
  region when the kernel's output operand is redirected — the arm is
  skipped-and-recorded, the gqa output chains stay pre-fusion);
- the CMX workspace allocation (FeasibleAllocation's placement — the
  io-copy dst words, the result DMA's src, the params dataAddr);
- the round-3 NCE conversion of the FC-route conv (m4's DPU form +
  its 352/224 fetch pair);
- the shave kernel bytes (the external toolchain) + the strides
  normalization decode;
- the MetadataSection / io.Network* payloads, the perf tick/activity
  cost model, the ELF symtab/rela finalization;
- the ≥3-execution-group fetch barrier wiring (no corpus form).
