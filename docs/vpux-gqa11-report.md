# vpux stage34-gqa11 (2026-12-01, branch stage34-gqa11) — THE α ROOT CLOSED: the decomposition now emits the reference's raw-import IR op-for-op; the tail mechanism pinned through a FULL-PASS refdump; SwapOperations translated — 310456 of 311384 B (managedBarrier first divergence +126 → +30)

THE MISSION: (1) the four decomposition deltas (α first), (2) the
cascade, (3) THE GATE.

## (a) THE α ROOT — closed and dump-verified

**The mechanism (fully derived, cited).** The reference's IR entering
the IE chain is the importer's walk of `ov::Model::get_ordered_ops()`
(IE.cpp:885) = `ov::topological_sort` (graph_util.hpp:240-278): a
stack DFS from [results, sinks, params], operands visited in forward
order, each node emitted once all its inputs are done. A hand
simulation of that DFS on the decomposed graph reproduces the
raw-import dump's op sequence EXACTLY — including the two order facts
that define α: the Q deinterleave chain lands at graph position 1
(the DFS reaches it through Multiply(first*cos) before the seqlens
chain), and Multiply_489 (first_mul_cos) sits BETWEEN Gather_467 and
Gather_468 (the DFS emits first*cos once its cos input is ready, then
descends into second*sin which pulls the sin Gather).

**The fix (group_query_attention_decomposition.rs):** `decompose()`
now emits directly in the sorted order —
[q-deinterleave, seqlens, position_ids, cos-gather, q.first_mul_cos,
sin-gather, q-rope-math, k-deinterleave, k-rope-math, scatters, mask,
sdpa, output] — with `rotary_embedding` split into `deinterleave` +
`rope_math(first_mul_cos: Option)` so the Q math's first Multiply can
be interleaved between the two gathers.

**The const inventory + order.** The reference's raw-import IR carries
9 const.Declares at the function entry — [typed_zero, minus_inf,
vert_range, hori_range, scatter_axis, k_perm_5d, one_minus_s,
position_range, q_perm_5d] — which is REVERSE ov-creation order (the
INTERNAL_CONSTANT 21..1 numbering pins creation order). Ours carried
17 (8 extra Reshape shape-consts + the folded scatter axis). Fixed:
- the Reshape shape-consts are created FOLDED into `shape_value`
  attrs (the importer's Reshape parser form, IE.cpp:2190-2210 — the
  ov frontend folded the shape Constants before the import ever saw
  them; the canonicalizer's own tests already used this 1-operand
  form);
- the ScatterUpdate axis rides as the 4th const OPERAND (the
  raw-import 4-operand form), resolved by the NEW
  `ScatterUpdateConvertConstToAttr` canonicalizer fold
  (scatter_update.cpp:33-64, translated 1:1) at the post-import canon.

**The verification:** `gqa11_stage00_ops` (tests/gqa11_dbg.rs) — our
stage-00 output matches gqa-rawimport-BEFORE.ir op-for-op: the 42-op
sequence, the 9 consts in the pinned order, the shapes. The wave-4
pin and the wave-6 oracle re-pinned (const.Declare 17→9 at stages
00/01 = the reference's own count; every other count unchanged).

## (b) The cascade — the tail mechanism pinned end-to-end

A FULL-PASS refdump was generated (`vpux-refdump.sh zattn-gqa-rot
".*" BEFORE` — 565 passes, the true DefaultHW pipeline order; the
pass list is now on disk for every future bisect). Findings:

1. **ShapeTo4D (#128)** 4D-ifies the seqlens Add with the seqlens_k
   BLOCK-ARG target materialization AT THE BLOCK BEGIN — mlir's
   `computeInsertPoint` (DialectConversion.cpp:62-69: block args
   insert at `insertBlock->begin()`). OUR conversion driver was
   already faithful (`compute_insert_point`); the ref has the same
   block-top form at its #129 position. Our stage-11 output ≈ the
   ref's #129-entry state.
2. **SwapOperations (#136)** — the restructure owner: SwapWithBias<
   IE::AddOp> (swap_operations.cpp:269-417) swaps the single-value
   bias through the AffineReshape: From `x → AR → Add(AR(x), const)`
   To `x → Add(x, const') → AR`. That is what moves the seqlens chain
   to the reference's [Add(seqlens_k)[1], AffineReshape after] form.
   **TRANSLATED** (src/vpux/passes/swap_operations.rs, corpus-scoped
   with the full condition set: getConstParentOp, one-use parent,
   isSingleValueBias, reshapeSingleValueConstant; unit tests for the
   firing + the multi-use decline) and wired into the gqa stage list
   as 12c-swap-operations + 12d-canon-postswap (members 136/137;
   members 130-135 are corpus no-ops). The swap FIRES on the seqlens
   chain (the wrap-entry loc `attn.past_seqlen.add_0` — the new Add
   takes seqlens_k directly).
3. **The reference's own seesaw, and our remaining divergence:** the
   ref's SECOND ShapeTo4D (#224, after FuseActivationOps #207)
   re-4D-ifies the swapped Add again (its #225-exit shows the
   block-top Reshape + 4D Add), and something in #226-#231
   (SwapConvertWithSWOp / OptimizeActivations / the canonicalizers)
   returns it to [1D Add, AR] by the ConvertBatchedLayerTo1N entry
   (#232). OUR 13-convert-shape-to-4d-late sits ~65 members EARLY
   (right after fuse-scale) — it re-4D-ifies the swapped Add at the
   wrong pipeline position, recreating a block-top materialization
   (`attn.past_seqlen.add_0.target` at wrap position 1). **The
   pinned next owners:** (i) move 13-late to its true position
   (post-fuse-activation-ops, pre-batched-1n); (ii) pin the
   #225→#232 re-restructure pass; (iii) the tail-side β (the extra
   gather reshape_output) and δ (posids SubView ×6-vs-×4 — the
   reference's unrolled Add keeps the [1] broadcast operand whole,
   ours slices it too).

## (c) THE gqa vpux-diff (this tree)

```
DIFFER: a=310456 bytes b=311384 bytes, first divergence at file offset Some(352)
  [ 3] MetadataSection                  OK  (96368)
  [ 4] buffer.Constant.0.constant       DIFF a=8960 b=8928  (first payload divergence +4)
  [ 5] shave.text                       OK  (156512)
  [ 7] shave.params                     DIFF a=6320 b=6320   (+1)
  [ 8] program.managedBarrier           DIFF a=696 b=744     (+30)  ← was 720/+126 pre-α
  [10] task.shave.invocation.0.0        DIFF a=1920 b=1920   (+56)
  [11] task.dpu.invariant.0.0           DIFF a=2112 b=2112   (+69)
  [12] task.dpu.variant.0.0             DIFF a=1344 b=1568   (+30)
  [13] task.dma.0.0                     DIFF a=6272 b=6272   (+248)
  [14] task.dma.0.1                     DIFF a=1568 b=1568   (+64)
  [17] program.workItem                 DIFF a=960 b=960     (+128)
  [20] program.mapped_inference         DIFF a=2432 b=2432   (+816)
  [22] perf.metrics                     DIFF a=320 b=320     (+16)
  [45] rela.task.dma.0.0.symtab         DIFF a=1224 b=1176
  [47] rela.task.dma.0.1.symtab         DIFF a=240 b=192
  [49] rela.program.workItem.symtab     DIFF a=144 b=144
```
managedBarrier moved 720→696 (target 744) with the head matching
+126→+30 further in — the barrier-graph cascade is converging toward
the reference's own count (29 vs 31 barriers). The remaining 928 B is
dominated by the misplaced-late-ShapeTo4D cascade (dpu.variant
1344-vs-1568 unchanged) + the band permutation.

## (d) THE COMPILE-PERF GATE — GREEN

median 0.0082 s vs the reference's own 0.089 s = ratio 0.09 (runs
0.0080-0.0084, tight; the 0.0427 of the gqa10 report was measured
under the concurrent zdec session's load).

## (e) The honest state

- **THE GATE is NOT asserted** — 310456 of 311384 B. α is CLOSED at
  the decomposition (dump-verified op-for-op), and the first cascade
  stage (SwapOperations) is translated and firing — but the wrap-entry
  op order still diverges at position 1 because our late ShapeTo4D
  runs ~65 members early and re-4D-ifies the swapped seqlens Add. The
  next session's precise work list is in (b).3.
- rope (66224) + m4 (32528) + mnist (86000) FULL-BLOB BYTE GATES
  IDENTICAL (the decomposition changes are GQA-only; the canonicalizer
  addition is corpus-silent); 1035 tests green; fmt clean; `zeolite
  blob` sha256 795525b2…c96 unchanged; goldens untouched; every cargo
  invocation through scripts/build-sem.sh.
- New machinery: the FULL-PASS refdump (~/.cache/zeolite/refdump/
  zattn-gqa-rot.BEFORE.ir, 565 passes — the true pipeline order on
  disk for every future tail bisect) + tests/gqa11_dbg.rs (the
  stage-00 dump + the per-stage typed op census).

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) | — (done) |
| zattn-m4 | IDENTICAL (32528 B) | — (done) |
| mnist-12 | IDENTICAL (86000 B) | — (done) |
| zdec2 | 853368 B (forms hold) | zdec13's surface (concurrent) |
| zattn-gqa-rot | EMITS (310456 of 311384 B; α CLOSED, SwapOperations landed, managedBarrier +30) | **the late-ShapeTo4D position (ref #224) + the #225-#232 re-restructure + β/δ** → THE GATE |
