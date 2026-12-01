# vpux stage36-zdec18 (2026-12-02, branch stage36-zdec18) — **THE MISSION GATE: the zdec2 FULL BLOB IS BYTE-IDENTICAL (852248 = 852248, ALL 46 SECTIONS)** — the last five sections closed (the rope-kernel scalar word, the two barrier consumer counts, the invocation's next-aki DDR pointers, the "dpu CMX cascade" — which was never the allocation, and the final file byte: the DDR section size)

THE MISSION: close zdec17's five remaining sections toward
`the_zdec2_full_blob_diff` -> IDENTICAL. THE GATE IS MET:

```
IDENTICAL (852248 bytes)
```

## (a) THE FIVE ROOTS, each 1:1

The bisect instruments: the byte-level section probe
(/tmp/opencode/zdec18_probe.py — per-section diff runs), the
reference's own IR (refdump BEFORE/AFTER
AssignPhysicalBarriers / OptimizeBarriersSlotsUsage /
UpdateSwKernelParams / FindWlmEnqueueBarrierWithPages — the
managedBarrier counts are only final AFTER the last VPURT pass), the
per-task wait/update walk-index census, and the FWLM pre/post delta
probe (tests/zdec18_dbg.rs, the run_chain_opt stop-before-FWLM arm of
the shared zdec17 harness).

1. **shave.params' rope-kernel scalar word** (+2257, 104 bytes / 4
   chunks; rela addends +4 on 16 entries): our scalar-arg filter
   coerced every SwKernelRun attr to ONE u64 word and DROPPED
   non-integer attrs, where addBasicAttrToVector
   (sw_kernel_rewriter.cpp:128-138) serializes TYPED — IntegerAttr
   as its i64 getSExtValue (8 B), FloatAttr as a C float (4 B). The
   zdec2 rope kernels' mode scalar is a FloatAttr 1.0 (carried in our
   IR as the Opaque "1.000000e+00 : f64" print form, parsed here) ->
   the golden's 0x3F800000 word at each rope chunk's struct end with
   the dims/strides arrays +4 B past it; the rope corpus golden's
   word at 160 stays the INTEGER 1 (8 B, dims at 168 — unchanged,
   rope gate green).
2. **managedBarrier's two consumer counts** (entries 8/23, ours 3 vs
   gold 4, pids 14/15): our FindWlmEnqueueBarrierWithPages resolved
   the task queue via the BarrierInfo MAP lookup only, which returns
   (UNKNOWN, 0) for every SHV task when fifo-per-shave-engine is off
   (the NPU40XX config — the map omits SHAVE_ACT,
   barrier_info.cpp:2924-2931) with NO fallback, collapsing
   softmax_intile_0/1 (and rope_k_1tile_0/1) onto ONE queue so only
   the LAST tile per page stayed a boundary task — the first tile
   lost its enqueue-barrier wait (the staging-write -> OOO-read edge
   of the zdec17 report). The reference's handler getTaskQueueType
   (barrier_pages_split.cpp:345-352) FALLS BACK to the direct op
   query (VPURT::getTaskQueueType(taskOp, false), task.cpp:83-121)
   when the map lookup is not initialized — the direct query returns
   SHAVE_ACT and getTaskQueueTypeWithExplicitFifo (:358-371) then
   applies the FAKE per-task id, making every SHV task its own FIFO.
   Pinned on the reference's own AFTER-FWLM dump: page-1
   last-boundary {33,35,36}, page-3 {60,61,62} — ours now reproduces
   both (was {33,36}/{60,62}).
3. **task.shave.invocation's next_aki_wl_addr** (+92, ours small
   offsets vs the golden's absolute CMX addresses): the golden's
   form is LinkEnqueueTargetsPass's SHV ROUND-ROBIN
   (link_enqueue_targets.cpp:147-193) — with fifo-per-shave-engine
   disabled, an enqueue range of >= 3 invocations links TWO lists,
   invo(i+2).linkToTask(invo(i)), so invocation i's chain successor
   is invocation i+2 of the SAME enqueue range;
   KernelInvocationRewriter's findNextInvocationSymbolRef
   (kernel_invocation_rewriter.cpp:52-71, the distance-2 search)
   carries that successor's WLM task-location slot as the plain CMX
   word (no rela — the golden's rela section holds only the 42
   +8/+16 entries). Ranges shorter than 3 carry 0. The golden's
   nonzero set {0,1,2,5,6,7,8,13,14,17,18} = exactly the non-last-two
   members of the five >=3 ranges. The former form wrote the
   in-section offset (i+1)*96.
4. **dpu.invariant's four "CMX cascade" pointers** (descs 4/9/15/20,
   ours +0x100/+0x800): NOT an allocation difference — all 65
   DeclareBuffer offsets were already byte-identical (proven against
   the reference's FeasibleAllocation-AFTER dump). The root:
   nce_operand_addr's SW.Kernel arm took operands.last() — the LAST
   unrolled tile's output buffer — for EVERY result, where the value
   walked in is RESULT 0 (the ConcatView over the tiles); the
   attention-projection convs' act_offset landed 0x100 (one
   1x16x2x4-f16 tile) / 0x800 (one 1x256x2x2-f16 tile) past the
   golden's tile-0 windows. Now result i -> output_buffs[i] (the
   LAST n_results operands, AttrSizedOperandSegments ops.td:1135 —
   the same fix resolve_addr's SW.Kernel arm carries since zdec17).
5. **dpu.variant's eight var_cfg chains + THE LAST FILE BYTE**:
   the next_sram_job chain cuts at the ENQUEUE-GROUP boundaries, not
   the WLM pages (LinkEnqueueTargetsPass:128-141 hard-links each
   enqueue range into one chain, the enqueue op submits only the
   head). The zdec17 note had misattributed the golden's breaks
   3/9/12/16/21 to pages — the page breaks are 1/3/10/13/17, only 3
   coincides; the enqueueBarrier runs are exact. With the chains
   closed, ALL 46 sections were byte-identical but ONE file byte
   remained: buffer.DDR.0's NOBITS size (ours 0, gold 10240) — the
   DDR allocation extent (max offset+size over the StaticAlloc
   staging windows and the DDR DeclareBuffers; byte-proven across
   the corpus: zdec2 10240, gqa 8320, rope/m4/mnist 0 — the former
   unconditioned 0 only matched the size-0 corpora).

## (b) THE CASCADE

With the five roots closed: **shave.params + rela.shave.params,
program.managedBarrier, task.shave.invocation, task.dpu.invariant,
task.dpu.variant** all dropped out of the diff, and the final
file-byte (the DDR size in the section header) with them — the
zdec2 blob is BYTE-IDENTICAL, 852248 = 852248.

## (c) THE zdec2 vpux-diff (the deliverable)

```
IDENTICAL (852248 bytes)
```

All 46 sections OK — the whole constant band, workItem, BOTH dma
sections, BOTH dma rela sets, the bootstrap, the shave
runtime/range/params, BOTH dpu sections, the invocation,
managedBarrier, mapped_inference, perf.metrics, all the
notes/symtabs, and the logical sections (metadata.cmx, DDR.0, CMX).

## (d) PERF

- **zdec2 compile**: 0.1331-0.1454 s median across three runs (the
  zdec6 gate's bar 0.1236 still FAILS — the documented PRE-EXISTING
  merged-HEAD regression: 0.1876 s at the merged HEAD cc330e3
  UNMODIFIED, baseline-reproduced by zdec17; this session's changes
  IMPROVE it further 0.16 -> ~0.14; the concurrent gqa16 session's
  load explains the run-to-run spread). The pass-time profile is
  UNCHANGED from the zdec16/zdec17 record (FeasibleAllocation 0.015,
  SparsifyWeights 0.011, canonicalizers ~0.005x6, cse ~0.0036x3) —
  none of this session's changes add measurable cost (the
  enqueue-group run walk is O(n) per variant). Attributed, honestly
  not fixed — the remaining gap is the zdec16+gqa14 MERGE composition
  (the canonicalizer/FeasibleAllocation cost), not this session's
  surface.
- rope/m4/mnist compile gates green (vpux_gate_check 7/7).

## (e) THE HONEST STATE

- **rope**: blob IDENTICAL (66224 B) — green, pre- and post-fmt.
- **m4**: blob IDENTICAL (32528 B) — green.
- **mnist-12**: blob IDENTICAL (86000 B) — green.
- **gqa**: the full-suite run includes the gqa gates — 1062 green
  (the shared-file edits carry `GQA RECONCILE (zdec18):` notes — the
  scalar-arg typing, the boundary-task fallback, the next_aki model,
  the enqueue-group chain predicate, the resolver result-index fix:
  all additive for the gqa single-group forms; gqa16 runs
  concurrently on the as_fc window).
- **zdec2**: **IDENTICAL, 852248 = 852248 — THE GATE.**
- **tests**: 1062 green, 1 failed (zdec6_dbg_compile_perf — the
  documented pre-existing merged-HEAD regression, see (d)). fmt
  clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens read-only; every cargo invocation through
  scripts/build-sem.sh; nothing over 10 MB in /tmp (the probe names
  are /tmp/opencode/zdec18_*).
- **Instruments landed**: tests/zdec18_dbg.rs — the FWLM pre/post
  delta probe, the task-forms/per-barrier walk-index census, the
  boundary-set debug (ZDEC18_FWLM_DEBUG), the aki-slot/enqueue
  model, the variant-slot/chain decode, the buffer-offset and
  DDR-extent probes; tests/zdec17_dbg_common.rs gained the
  run_chain_opt stop-before-FWLM arm (shared with zdec17's
  harnesses).

## Commits (this session)

1. `zdec18 (1)` — the rope-kernel scalar word: shave.params +
   rela.shave.params byte-identical (the typed
   addBasicAttrToVector serialization; the Opaque FloatAttr parse).
2. `zdec18 (2)` — the boundary-task FIFO model: the direct-query
   fallback + the fake per-task id — managedBarrier byte-identical.
3. `zdec18 (3)` — the next_aki round-robin, the resolver
   result-index fix, the enqueue-group chain cut, the DDR extent —
   THE FULL BLOB IDENTICAL.
4. `zdec18 (4)` — this report + the TRANSLATION_PLAN stage36-zdec18
   entry.
