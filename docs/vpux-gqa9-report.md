# vpux stage33-gqa9 (2026-12-01, branch stage33-gqa9) — root 3's content half + root 1's bootstrap/managedBarrier-chain emitters CLOSED — program.bootstrap BYTE-IDENTICAL, the weights-table PPE scale word lands, the band assembled in declare order — 309656 of 311384 B

THE MISSION: (1) the scheduler order walk, (2) the band declare-order,
(3) the LinearScan liveness reuse, (4) THE GATE.

## (a) ROOT 3 — the content half CLOSED (commit 1)

**The weights-table PPE scale word.** The golden's 16-entry weights
table (the qk conv's, CMX weightsPtr 105920-class) carries the packed
PPE scale `f3 04 b5 3d` in every entry's word 2; ours carried
`00 00 80 3f` (1.0f). The value is EXACTLY 1/sqrt(128) — the SDPA
query scale. THE CHAIN (pinned from the reference dumps):

- the reference's pre-conversion IR (the refdump BEFORE
  ConvertIEToVPUNCE) carries `IE.Convolution {static_scale =
  0.0883883461}` on the qk conv — FuseScale's
  FuseStaticScaleToPpeBackward folded the SDPA query-scale Multiply
  into the conv's static_scale (fuse_scale.cpp:838-843);
- ConvToNCE threads `origOp.getStaticScaleAttr()` into
  WeightsTableParams' constScale (convert_IE_to_VPU_NCE.cpp:220, the
  DepthConv twin at :655) — the weights-table PPE word =
  toHex(constScale) on the float-float path;
- our ConvToNCE/DepthConvToNCE passed `const_scale: None` (our
  FuseScale/fuse_scale.rs already sets the attr — verified
  `static_scale=Some(Float(0.0883883461356163))` entering stage 24).

Fixed 1:1: `read_static_scale` at both sites. The band's 16-entry
table now carries the golden's own `f3 04 b5 3d`.

**The band assembly order.** The golden's band = const.Declare IR
order (the AFTER-IR dump pins the slot map 1:1 to the declare order:
[Select pair @64/…, Add_466 @128, Greater @192, Add_557 @256,
SDPA_562_19 zeros @320, Subtract @3392, SDPA_562_21 table @3456,
SDPA_562_22 table @3712, SDPA_562_23 zeros @5760, SDPA_562_24
@8832] = 8928 B). NOT DMA-task order: the golden's first DMA src
relocation carries addend 3392 (the Subtract) while its band starts
with the Select pair — the two orders differ in the reference itself.
Our gqa8 model (DMA-task order) matched mnist/m4/rope/zdec2 only
because the orders coincide there. collect_constant_slots now
computes the DMA-read SET (the same chain walk) and emits in
const.Declare program order (MoveDeclarationsToTop preserves it). The
16-entry table landed on the golden's own slot 3456.

**Remaining band owners** (the order half): our const.Declare ORDER
is `[Subtract, Add_466, Greater, Add_557, Select×2, SDPA23, 21, 24,
19, 22]` vs the reference's `[Select×2, Add_466, Greater, Add_557,
SDPA19, Subtract, SDPA21, 22, 23, 24]` — three permutations: the
Select pair's position (ours 5th/6th, ref 1st/2nd), the Subtract's
(ours 1st, ref 7th), and the SDPA group's internal order. These are
the IE-decomposition/canonicalizer const-CREATION orders (the consts
are re-created by the fold patterns at their consumers' positions) —
entangled with the op-order walk (root 1). Plus the weightsPtr CMX
offsets (root 2: our fused-const CMX base is 256 B lower).

## (b) ROOT 1 — the bootstrap CLOSED + the managedBarrier chain (commit 2)

**program.bootstrap: 120 B DIFF → OK (64 bytes, BYTE-IDENTICAL).**
Two 1:1 fixes:

- `setBarrierIDs` (VPUMI40XX/wlm_utils.cpp:132-154): per PHYSICAL id,
  each ConfigureBarrier (program order) chains to the next
  same-pid barrier via next_same_id = the next barrier's VIRTUAL
  index (the ConfigureBarrier program-order ordinal — the
  VPURegMapped::IndexType value). Our writer hardcoded u32::MAX. Our
  pid landscape already carries the reuse (BAR16..29 reuse the pids
  of BAR0..15), so the chain words now match — the section's first
  divergence moved +0 → +16.
- `AddBootstrapBarriers` (VPUMI40XX/passes/add_bootstrap_barriers.cpp
  :35-73): ONE entry per UNIQUE physical id, first-encounter order,
  carrying the barrier's VIRTUAL index (bootstrap_rewriter.cpp:18-19
  reads the IndexType, not the pid). Our old form wrote ALL pids
  sorted with duplicates (30 entries vs the golden's 16).

**The pinned remaining root-1 owners** (all downstream of the task/
barrier graph):

1. **The barrier count: ours 30 vs the reference's 31.** THE MISSING
   BARRIER IS THE COS-GATHER'S. Our cos_gather SW kernel UPDATES the
   `.memperm_NCWH` barrier (2 producers on pid 0; golden e7:
   prod=1) — a barrier our pipeline MERGED that the reference kept
   separate: the reference's cos SW updates its OWN Gather_467
   barrier, the cos GatherDMA waits Gather_467. Additionally the
   reference's sin SW waits THREE barriers (`waits(%Transpose_517_1,
   %Gather_467, <anon>)`) where ours waits one — the wait-set
   richness around the gather chain differs (the merge/
   removeRedundantBarrierProducersAndConsumers decisions).
2. **The managedBarrier second block**: the reference's second-block
   barriers (vids 16..30) reuse vids [0..7, 9..15] (vid 24 reuses
   pid 14 of vid 9); ours (vids 16..29, ONE FEWER) reuse [0..8, 10,
   11, 12, 13, 15] — a consequence of (1).
3. **~12 producer/consumer count diffs** on the barrier entries
   (e5 cons 2-vs-1, e8 cons 4-vs-1, e15 cons 2-vs-4...) — the
   task-graph wiring.
4. **The enqueue counts** (e0 enq 22-vs-3, e8/e9 wi+enq) — the
   enqueue machinery.
5. **The task ORDER** (task.dma.0.0/0.1 content): pinned divergence
   at sequence position 8 — the reference emits the scatter
   input-0-CMX DMAs at 8/9 (right after position_ids at 7, BEFORE
   the const DMAs pad_filter/expand_input/weights at 10-12); ours
   emits the const DMAs first and the scatter DMAs at 14/16. The
   round-walk ready-order depends on the barrier graph, so this is
   blocked on (1).
6. **The WLM pages**: the reference's tasks/barriers carry wlmPage
   0..3 (8/8/8/7 barriers per page); ours carry NO wlm_page attr —
   workItem 256-vs-960 and mapped_inference/perf are owned by the
   pages machinery (zdec11's concurrent surface on the same
   barrier/scheduler substrate).

## (c) ROOT 2 — unchanged, closer baseline

The 42-buffer slot map: our addresses 98304/98368/98880/99392/
100416/101440/102464/104640/105664... already match; the reference's
heavier liveness sharing (100032 ×4, 100096 ×3, 104512 ×2...) and
the scatter buffer set remain unbuilt. The weights-table CMX base
(105664 ours — matching the reference's AFTER-FeasibleAllocation
SDPA_562_28 at 105664! — vs the final golden 105920 after
FuseConstants' repointing) is owned here.

## (d) THE COMPILE-PERF GATE — GREEN

median 0.0514 s vs the reference's own 0.089 s = ratio 0.58 (the
machine is LOADED — the parallel zdec11 session + the desktop; the
same box measured HEAD at 0.0665 under the same load, so the change
is not a regression; the quiet-machine baseline was 0.0100).
NOTE: `zdec6_dbg_compile_perf` FLAKES under this load (HEAD solo
fails it at 0.1518 vs the 0.1236 bound; my branch solo passes at
0.1151) — load-induced, not a regression.

## (e) The honest state

- **THE GATE is NOT asserted** — 309656 B vs 311384 B (the bootstrap
  closure moved the total; the band is now 8960 vs 8928 — 32 B OVER
  on the order permutation, and the missing 31st barrier's chain
  entries). 15 diff sections (was 16): program.bootstrap JOINED the
  byte-identical set (now asserted in the_gqa_state_pin along with
  rela.task.dma.0.1.symtab.io.NetworkOutput).
- The byte-identical set: shave.text/.data/.runtime,
  task.shave.range + relas, MetadataSection, metadata.cmx, the CMX
  workspace, io.NetworkInput.6, rela.shave.params, the symtabs,
  rela.task.dma.0.1.symtab.io.NetworkOutput, **program.bootstrap**.
- rope (66224) + m4 (32528) + mnist (86000) FULL-BLOB BYTE GATES
  IDENTICAL after every commit; 1011 tests green; fmt clean;
  `zeolite blob` sha256 795525b2…c96 unchanged; goldens untouched;
  every cargo invocation through scripts/build-sem.sh.
- The next session's entry points, dependency-ordered:
  1. The cos-gather barrier (our merge vs the reference's separate
     Gather_467) + the sin SW's 3-barrier wait set — the barrier
     graph correction that unblocks the count, the chains, the
     producer/consumer counts, and the task ORDER walk.
  2. The WLM pages merge from zdec11 (workItem/bootstrap-per-page/
     mapped_inference/perf).
  3. The const.Declare creation order (the fold re-creation
     sequence) for the band's remaining permutations.
  4. The LinearScan liveness sharing (root 2).
  5. Then THE GATE: flip the_gqa_state_pin to the asserting
     the_gqa_full_blob_diff.

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) | — (done) |
| zattn-m4 | IDENTICAL (32528 B) | — (done) |
| mnist-12 | IDENTICAL (86000 B) | — (done) |
| zdec2 | 853368 B (21-task form holds) | zdec11's WLM pages root |
| zattn-gqa-rot | EMITS (309656 of 311384 B; bootstrap IDENTICAL, the PPE scale word + the declare-order band model landed) | barrier graph (cos-gather) → pages merge → declare order → liveness → THE GATE |
