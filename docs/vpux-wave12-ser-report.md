# vpux wave 12 — the FINAL SERIALIZATION session (2026-11-30, branch stage25-mi40)

ConvertVPUIP2VPUMI40XX's task-section serialization — the 224-B
VpuDMATask descriptors, the 64-B work-item entries, the
mapped-inference op — plus the six fixed-content ELF-lowering members.
All commits green (`cargo test` 829, fmt, `zeolite blob` sha256
795525b2…c96 unchanged, goldens untouched).

## (a) The serialization status per section (with citations)

| golden section | emitter | status |
|---|---|---|
| program.managedBarrier | wlm_sections.rs (wave 11) | BYTE-IDENTICAL (m4 + rope) |
| program.bootstrap | wlm_sections.rs (wave 11) | BYTE-IDENTICAL (m4 + rope) |
| note.MappedInferenceVersion | content_sections.rs | **BYTE-IDENTICAL** (both) — the Elf64_Nhdr [4, 16, 0xA000, "MIV\0", (11,4,10,0)] |
| note.LoaderABIVersion | content_sections.rs | **BYTE-IDENTICAL** (both) — the (1,2,2) GNU ABI note |
| meta.PlatformInfo | content_sections.rs | **BYTE-IDENTICAL** (both) — [0x20, 0, 1, 8, 4] |
| compatibility_string | content_sections.rs | **BYTE-IDENTICAL** (both) — "compiler=8.5;npu=4000;t=1;elf=1.2.2;mi=11.4.10" (export_utils.cpp:16-22) |
| info.compiler.hash | content_sections.rs | **BYTE-IDENTICAL** (both) — [0x20,0,0x28,1] + the reference-build sha fb82376a…b03a (pinned: the build identity is not derivable from our tree) |
| perf.metrics | content_sections.rs | **BYTE-IDENTICAL modulo the named derivation** — freq/bw/scales/activity layout + every fixed word exact; the 5 tick rows + the activity factor are per-network (getBWTicks(module) + the activityFactor attr) |
| task.dma.* | task_sections.rs | **FORM-EXACT** — every DMA task our rope chain carries serializes to EXACTLY the golden counterpart descriptor (cfg/widths/masks/sched/pad); the address words + the SyncDMA ord bit are the named residuals (below); m4's overlap rows exact incl. the io-copy |
| program.workItem | task_sections.rs | CONTENT — the 64-B entries with the golden's type/unit/sub_unit form + the wi_desc_ptr relocation model; ours is 2 entries (1 DMA list + SHV) vs the golden's 3 (the CMX-channel list is the divergence) |
| program.mapped_inference | task_sections.rs | CONTENT — every field offset byte-proven against the golden (the list refs, barrier_configs, the MMI refs, final_barrier, the used flags, bootstrap_workitems_count); the count rows carry the named divergences |
| program.nnrt_config | task_sections.rs | CONTENT — the logaddr word exact; the shv_rt words pinned (the shave-runtime section is the gap) |
| task.shave.range/invocation | — | GAP — the SW task serialization (the VpuActKernelRange/Invocation forms are decoded in the module doc; the shave text/params/runtime sections are the dependency) |
| task.dpu.*, buffer.CMX_NN | — | GAP — UPSTREAM (stage 2a composition, the parallel session) |
| MetadataSection, io.Network* payloads, symtab content, the ELF finalization | — | GAP — the container is wave-0 proven; the relocation CONTENT model landed this wave (the link chain + the address words + the section refs) |

## (b) The divergence findings vs our derived field knowledge

1. **The cfg words CONFIRM our derivations** — the golden's
   0x00010000AFFFF000 (1D OOO copy), 0xBFFFF000 (in-order),
   0xEFFFF000 (the width-0 SyncDMA: memset_en + OOO),
   0xBFFFF001 (2D) match dma_composer.cpp:246-262 bit-for-bit
   (types.td:744-765), including the field set the wave-1
   `DMA_CFG_1D_COPY` constant had right and the workload emitters
   pinned. No disagreements found.
2. **The list-index model corrected (a wave-11 finding)**: the DMA
   descriptor lists are per-QUEUE (tile, channel) with the channel =
   the DMA direction over the SOURCE memory kind — the golden's
   task.dma.0.0 DMAs all read DDR sources while task.dma.0.1[0] reads
   the CMX workspace 0x40218200. The wave-11 maximal-runs heuristic
   agreed on the reference's form by coincidence (its result DMA is
   both CMX-channel AND a post-compute run). On OUR DDR chain the
   kernel lands at work item 1, not 2.
3. **The FetchDMA placeholders decoded** (the AddPlaceholderFetchDMAsPWLM
   gap): the golden's list heads carry 2 placeholder FetchDMAs = the
   compute task-section descriptor-group fetches — rope: width 40 (=
   task.shave.range.0.0) → CMX 0x402040d8 and width 96 (=
   task.shave.invocation.0.0) → 0x402051a0 (= wi[2].desc_ptr), src
   rela'd to the task sections (rela.task.dma.0.0.symtab), no barrier
   masks, ord=0 (the fetch-task composer differs from dma_composer —
   a first-on-queue descriptor should be in-order under the OOO pass);
   m4: width 352/224 = the invariant/variant lists (the DPU work
   item's desc_ptr 0x4020cb20 = the variant fetch's dst). Their
   presence ALSO flips the SyncDMA's ord bit (3rd on queue → OOO).
4. **The DDR→CMX divergence sharpened**: the golden's shave inputs
   land at 0x40218000+ (CMX workspace above the 0x18000 metadata
   reserve) — the io-copies, the weights const copy ([4]: 2480 B →
   0x40218000, the input-region barrier's producer), and the kernel
   output (0x40218200, the result DMA's CMX source → list 1). Our
   chain copies DDR→DDR (StaticAlloc) — one root divergence owning
   FOUR section residuals (the io-copy dst words, the weights copy's
   absence, the list-1 split, the result DMA's channel).
5. **The golden's LoaderABIVersion is (1,2,2)** — elf=1.2.2 (the
   compat string agrees); our wave-1 constant (1,4,0) was our own
   blob's form.
6. **The used flags are MASKS, not booleans** — dpu_used =
   fillBits(tileCount) = 1 on BOTH goldens (the rope blob has
   dpu_used=1 with zero DPU tasks); mapped_inference_rewriter.cpp:
   233-243.

## (c) The section ledger final state

Byte-identical: managedBarrier, bootstrap, note.MappedInferenceVersion,
note.LoaderABIVersion, meta.PlatformInfo, compatibility_string,
info.compiler.hash (7 rows, both entries). Form-exact-with-named-
residuals: task.dma.* (rope: 4/4 of our descriptors exact modulo the
ord bit + addresses; m4: the SyncDMA + io-copy rows), perf.metrics
(the tick/activity derivation), workItem/mapped_inference/
nnrt_config (the count rows). The gate (c) full-blob byte-equivalence
is BLOCKED by the composition dependency (stage-2a DPU + the shave
sections) and the DDR→CMX allocation — the honest deliverable is this
ledger with every non-composition delta closed or named.

## (d) Compile-perf numbers

Not reached — the full-blob emission is composition-blocked (see (c)).
The emitters are O(tasks) with no IR mutation; no perf concern is
recorded for the serialization path itself.

## (e) What remains (the named queue)

- the DDR→CMX allocation (FeasibleAllocation's CMX workspace for SW
  inputs — the root of four section residuals);
- AddPlaceholderFetchDMAsPWLM (the first-2-groups arm) +
  ResolveWLMTaskLocation + the fetch-task composer;
- the shave range/invocation sections + the shave text/params/runtime
  emission (the SW task serialization);
- the MetadataSection / io.Network* payload emitters (wave-1 forms);
- the perf tick/activity cost-model derivation;
- the ELF symbol-table/relocation finalization over the landed content
  model (AddELFSymbolTable/AddELFRelocations/SetOpOffsets);
- the stage-2a DPU composition (the parallel session) for the m4
  task.dpu rows.
