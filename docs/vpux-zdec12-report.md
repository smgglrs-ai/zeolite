# vpux stage33-zdec12 (2026-12-01, branch stage33-zdec12) — THE FFN-TAIL ROOT BISECTED TO THE FEASIBLE-ALLOCATION SLOT-REUSE CHAIN (dump-proven; the zdec11 root attribution corrected twice)

THE MISSION: close zdec2's final dump-proven root (the FFN-tail
barrier-graph shape) to byte-identical. The bisect is COMPLETE and
re-attributes the root — it is NOT a barrier_info/updateIR difference
and NOT WLM machinery: **the owner is the FeasibleMemoryScheduler
round ordering + LinearScan slot-reuse on zdec2's 76-exec graph**,
which feeds the BarrierOptimization merge decision through the
weights-DMA WAR (write-after-read) control edges. No pipeline code
was changed this session (the change is probe-only); the blob stays
853376 (golden 852248, developer-reachable 852184), and the honest
gate form is unchanged.

## (a) THE MACHINERY (commit 1)

- `tests/zdec12_dbg.rs` — two probes, private /tmp/opencode/zdec12_*
  names:
  - `zdec12_graph_at_barrier_optimization`: dumps OUR graph at the
    221_776 (pre-BO) and 221_777 (post-BO) positions in the
    ref_777_graph.txt oracle format (per-barrier producer/consumer
    censuses with `Kind:loc` task labels);
  - `zdec12_exec_deps_at_feasible_allocation`: the per-exec
    async-dependency census + the DeclareBuffer CMX slot map at the
    207_704/705 (pre/post-FeasibleAllocation) positions.
- `scripts/zdec12-ref-graph.py`: the reference-MLIR → barrier
  producer/consumer census extractor (reproduces ref_777_graph.txt
  byte-for-byte on 221_777; regenerates the 776 pre-BO oracle the
  same way).

## (b) THE BISECT — the corrected root chain (all dump-proven vs tree-r6)

1. **Our PRE-BO graph is RIGHT where it matters**: ours has the
   `%Multiply_84` barrier (pre-BO bar 69: the two Multiply_84 SHVs →
   the two Multiply_85 SHVs — identical to the reference 776's bar
   67), and the whole tail from `res_ffn_1` on matches the reference
   (ours pre-BO bar 72/73/74 ≡ ref bar 71/73/74; the
   MatMul_87-DPU-output → res_ffn_1 barrier EXISTS in ours — the
   zdec11 report's "lacks the MatMul_87_274 intermediate" was a
   numbering artifact, corrected).
2. **Our BarrierOptimization merges `%Multiply_84` into the
   MatMul_82-output barrier** (post-BO ours bar 43: prods = the
   MatMul_82 DPU + the two Multiply_84 SHVs). `canBarriersBeMerged`
   (barrier_info.cpp:3399-3421) condition 2 — "producers of B
   control consumers of A not in B" — is VACUOUSLY TRUE for us
   because our MatMul_82-output barrier's consumers are only the
   Multiply_85 SHVs. In the reference the same barrier carries ONE
   more consumer — the **lm_head weights DMA's WAR wait** — so the
   condition fails and both barriers survive (ref 777 bars 43+44).
   (Second correction to zdec11: the producer merged into our bar 42
   is the MatMul_82 DPU, not "the MatMul_87 weights DMA".)
3. **Where the reference's WAR waits come from**: FeasibleAllocation
   (207_704→705) — dump-verified, the lm_head weights exec's deps go
   `[] → [%MatMul_87_193, %MatMul_82_191]` in that pass — via
   `insertMemoryControlEdges` over the LinearScan slot map. The
   reference's layer-2 FFN weight slots are a tight reuse chain:
   MatMul_80-w @105984 (= o_proj_0-w's freed slot), MatMul_82-w
   @175616 (= o_proj_1-w's), MatMul_87-w @102400 (overlapping
   MatMul_80-w's span), lm_head-w @178176 (INSIDE MatMul_82-w's
   span). Each overlap produces exactly the ref's dep pair
   [previous-weights-DMA (FIFO), the DPU reading the overlapped slot
   (WAR)] — MatMul_82-w waits the o_proj_1 DPU, MatMul_87-w waits the
   MatMul_80 DPU, lm_head-w waits the MatMul_82 DPU.
4. **Why ours differs**: our layer-2 FFN weights land at
   146944/216576/286208/353792 — a fresh-region chain overlapping
   LAYER-1 weights (which die earlier), so our WAR edges point at
   layer-1 DPUs (ours lm_head-w deps = [layer-1 MatMul_46 DPU, ...])
   and the layer-2 join barriers never form.
5. **The first divergence is at the very start of the allocation**:
   ours puts q_0-w @98816 where the reference's rope cos/sin tables
   hold 98816..99328 (ref q_0-w @99328); and the post-FA SCHEDULE
   order already diverges around position 6 of 76 — the reference
   holds cos+sin adjacent then runs the qk/pv chains; ours runs the
   pad_filter/expand chain and the embedding gather between them
   (zdec10's "sin DMA after the embedding Gather" band-order owner
   and this root are THE SAME root). ~28 of the first 30 schedule
   positions differ beyond that point.

**ROOT CLASS**: the FeasibleMemoryScheduler's round ordering and the
LinearScan liveness/slot-reuse fidelity at zdec2's scale — the
scheduler-order/liveness surface. It is UPSTREAM of the BO merge
decision: the merge cannot be blocked without the real WAR edge, and
the WAR edge cannot exist without the reference's slot map, and the
slot map cannot match without the reference's schedule. There is NO
bounded local fix; closing zdec2 to byte-identical means reproducing
the reference's schedule+allocation for all 76 execs (the zdec11
report's "remaining translatable ~1100 B" is this surface, now
entry-pointed precisely).

## (c) THE zdec2 vpux-diff (the deliverable, unchanged this session)

```
DIFFER: a=853376 bytes b=852248 bytes, first divergence at +353
  BYTE-IDENTICAL: MetadataSection, .strtab, .symstrtab, shave.text
    (73184), shave.data, shave.runtime, meta.PlatformInfo, both
    notes, info.compiler.hash, compatibility_string, ALL io
    sections, program.metadata.cmx, buffer.DDR.0, buffer.CMX_NN.0,
    all three symtabs, task.shave.range.0.0 + its relas,
    rela.task.shave.invocation.0.0.symtab,
    rela.task.dma.0.1.symtab.io.NetworkOutput,
    rela.program.mapped_inference.symtab, program.nnrt_config
  EXACT SIZE: [18] program.bootstrap 64 = 64, [43]
    rela.program.workItem.symtab 216 = 216
  EXACT SIZE (content diff = the allocation root):
    shave.params, shave.invocation, dpu.invariant, dpu.variant,
    dma.0.1, mapped_inference, perf.metrics
  DIFF (count): buffer.Constant +1024 (the band ORDER = the
    schedule-order root), managedBarrier 48 vs 49, workItem 24 vs 25,
    dma.0.0 content, the dma link relas
```

The IDENTICAL gate is NOT met and is NOT honestly reachable without
the scheduler surface closing; the honest developer-reachable form is
unchanged (853376; the DEB 64-B boundary per zdec3 §4 applies only
after the translatable delta closes).

## (d) perf + the honest state

- **rope**: blob IDENTICAL (66224 B) — green.
- **m4**: blob IDENTICAL (32528 B) — green.
- **mnist-12**: blob IDENTICAL (86000 B) — green.
- **zdec2**: 853376 B, unchanged (no pipeline code touched).
- **compile perf**: rope median 0.0029-0.0050 s, m4 0.0054 s, mnist
  0.0155 s (green). The zdec6 zdec2-perf gate is RED on the
  documented load-flap boundary (0.124-0.134 s vs the 0.103 s gate at
  host load 3-4 with the parallel agents running; zdec10 measured
  0.1396-0.1416 in the same class) — pre-existing, not this change
  (test-files only).
- **tests**: 1010 green, 1 failed (the zdec6 perf flap above); the
  gqa state pin is GREEN at this HEAD (the gqa8 merge landed it).
- fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens read-only; every cargo invocation through
  scripts/build-sem.sh; nothing over 10 MB in /tmp
  (/tmp/opencode/zdec12_* names).

## (e) THE NEXT SESSION'S ENTRY POINT

The schedule-order divergence at FA run 2: diff our
`/tmp/opencode/zdec12_deps_705.txt` order against the ref 207_705
order position-by-position (the ref: [embedding-in, SHV, q_0-w,
kv_0-w, cos, sin, qk-table, qk-w, pv-w, ...]; ours inserts the
pad_filter/expand chain + the embedding gather between cos and sin).
The machinery to iterate is now in place (the two zdec12 probes +
the extractor). The likely owners, in dependency order: the
PrefetchDataOps two-FIFO merge order (prefetch_data_ops.cpp's
sibling-copy handling after the zdec10 dedup), the scheduler's round
tie-breaking (heap order / cycle costs), and the LinearScan
free-slot search — each checkable against the 207_705 oracle
directly. The gqa-9 parallel session's scheduler-order work on gqa
composes here (shared files: keep edits additive per the GQA
RECONCILE rule).
