# vpux stage35-zdec15 (2026-12-01, branch stage35-zdec15) — THE CONSTANT-BAND ROOT RE-DERIVED FROM THE GOLDEN'S OWN BYTES: the zdec14 "type-sized windows vs fused form" attribution is DISPROVEN (both sides fuse identically — the 34816-B fused consts are byte-identical); the real root decomposed to BYTE-EXACT accounting: 1024 B (one duplicated pad const) + 168 B (7 over-emitted work-item relas) + the band ORDER (the reference's canonicalizer reverses the top const sequence) + the gather-DMA descriptor form; 1192 + 64 fully attributed

THE MISSION: close the constant-band structural form (the zdec14
report's pinned final root: our fused [table][flattened blob] vs the
golden's pieced [table][compressed-weights window][sparsity-map
window]) to byte-identical.

## (a) THE BAND-FORM DERIVATION — the zdec14 attribution CORRECTED

**The premise was wrong.** Direct byte comparison of the two blobs
(scripts + probes below) shows:

- our fused weight constant at band slot 24576 (34816 B) and the
  golden's at slot 29184 (34816 B) are **BYTE-IDENTICAL**
  (`band[24576..59392) == golden[29184..64000)`, 0 of 34816 bytes
  differ). The head `[0, 24576)` (Constant_2, the embedding table)
  is also byte-identical.
- The golden does NOT keep the weights/sparsity pieces as separate
  windowed consts: its DMA queue 0.0 entry [6] reads ONE 34816-B
  source at Constant+29184 — the same fused [KG table 2048][flattened
  sparse blob 32768] form m4 uses. **zdec2 and m4 do not differ in
  band form at all** — FuseWeightsAttr::transform
  (const/attributes/fuse_weights_transform.cpp:23-58) appends each
  piece at `appendContentToVector`'s `getTotalAllocSize()` window in
  BOTH, and on this corpus the windows equal the raw folded bytes, so
  our raw concatenation coincides. The zdec14 report's "four separate
  DMA sources 24576/25600/28160/29184 = the golden's windows" reading
  conflated the fused const's own DMA with the SIX SMALL CONSTS'
  DMAs that happen to sit at those band offsets.
- The section-level window semantics the zdec14 report half-pinned IS
  real but inert here: `Const::DeclareOp::serialize`
  (const/ops.cpp:64-72) writes each const into buffer.Constant at
  `getBinarySize() = getContent().getType().getTotalAllocSize()` —
  the type's total-alloc window — and `SetOpOffsetsPass` assigns the
  running offsets in section-op order. On zdec2 every DMA-read
  const's window equals its compact size, so this changes nothing.

**The real structure of the remaining band delta** (all dump-proven):

GOLDEN band = `[Constant_2 24576][six small consts: 1024z, 256, 256,
1024, 1024, 1024z = 4608 B][13 fused consts 34816/34816/34816/69632/
69632/67584/34816/34816/34816/69632/69632/67584/26112]`.

OURS   band = `[Constant_2][fused q_0][fused kv_0][pad_filter 1024z
(task41)][EAC 256 (task37)][EAC-zero 1024 (task43/47)][EAC 1024
(task39)][fused o_proj_0 ... ][pad_filter 1024z (task45)][EAC 256
(task145)][EAC 1024 (task182)][fused ...]`.

The 13 fused consts appear in the SAME order on both sides (the
golden's final-IR order `[q_0, kv_0, o_proj_0, MatMul_39, 41, 46,
q_1, kv_1, o_proj_1, MatMul_80, 82, 87, lm_head]`, verified against
the ConvertVPUMI40XX2VPUASM-BEFORE refdump). The deltas are:

1. **(ORDER)** the golden places ALL six small consts between
   Constant_2 and the first fused const; ours scatters four after
   fused#2 and two after fused#8.
2. **(DEDUP)** the golden has ONE 8x64-f16-zero const (1024 B) read
   by BOTH layers' pad-filter DMAs ([12] and [14] read
   Constant+28160); ours has TWO identical such consts (band slots
   94208 and 408832) — exactly the +1024 B section-size delta.
3. The six smalls' identity (from the refdumps): the EAC-aligned
   zero (64x8 f16), four si32 4-wide tables (16x1x1x4 ×2, 64x1x1x4
   ×2), and the pad-filter zero (8x64 f16).

## (b) WHY the golden's order is what it is — the reversal pinned

The band order = the const.Declare order in the final IR (the
VPUASM section assembly appends in conversion-walk order —
`SymbolizationPattern::matchAndRewrite` → `moveOpToSection`, and
`SetOpOffsetsPass` walks the section block). The reference's final
const order was traced through its own IR dumps
(scripts/vpux-refdump.sh, all under ~/.cache/zeolite/refdump/):

- entering FuseConstants: `[cst(8x64z), si32 tables, cst_5(64x8z),
  13 weight consts, Constant_2]` — all at the function top, tasks
  below; FuseConstants inserts each fused const before its NCE task.
- entering async scheduling (MoveDeclarationsToTop #1): `[13 fused]
  [cst, cst_0..cst_2][Constant_2]` — the post-FuseConstants
  canonicalizer (pipelines.cpp:128) has already hoisted the fused
  consts ABOVE the old survivors.
- entering ConvertAsyncOpsToTasks: `[13 fused][6 smalls]
  [Constant_2]` (PatchWeightsTable added two si32 tables in
  between).
- entering the FINAL MoveDeclarationsToTop (HardwareAdaptation's
  last member): **`[Constant_2][reversed smalls][reversed fused]`** —
  the canonicalizer between ConvertViewOpsToDeclarations and the
  hoist (canonicalizer run #51 of 54, isolated by dumping
  `Canonicalizer BEFORE`/`AFTER` and diffing run-by-run) REVERSED
  the entire 20-const top-of-function sequence. The same dump pair
  shows the reversal is not a rename artifact: all 20 ops moved
  (SSA renumbering of the smalls is print-order naming).
- the final order is then stable through UnrollSwKernel and the
  VPURT→VPUMI40XX tail into the band.

So the golden's `[Constant_2][smalls][fused]` is a **canonicalizer-
induced reversal** of `[fused][smalls][Constant_2]` — behavior of
the reference's REAL mlir canonicalizer that our hand-transcribed
CanonicalizerPass does not reproduce (our canonicalizer is the
documented wave-4 partial surface; it has no const
move/dedup hooks). The 64x8 EAC zero pair also shows the canonicalizer
(or an adjacent CSE) DEDUPLICATING identical consts at IE-stage
canonicalizer #29→#30 (two tensor 64x8 zero consts in, one out),
while the 8x64 pad-filter zero is created ONCE LATE in the reference
(first appears at canonicalizer #48-era, the PatchWeightsTable/
VPUIP-tail region) where OUR chain creates it twice in EAC.

## (c) THE CASCADE — the remaining 1192 B + 64 B, byte-exact

```
DIFFER: a=853440 bytes b=852248 bytes, first divergence at +353
  (the section ledger is unchanged from zdec14: metadata.cmx,
   workItem, managedBarrier, bootstrap, all io/symtab/rela-of-OK
   sections IDENTICAL; the diff set is buffer.Constant +1024,
   rela.task.dma.0.0.symtab +4 entries (96 B),
   rela.task.dma.0.1.symtab +3 entries (72 B), and same-size content
   diffs in dma.0.0/dma.0.1/shave.params/managedBarrier tail bytes)
```

THE ACCOUNTING (complete, verified against the golden's own relas):

- **1024 B** = the duplicated 8x64 pad-filter zero const (b2).
- **96 B** = 4 work-item descriptor relas our emitter writes in
  task.dma.0.0 that the golden does not (golden queue-0.0
  descriptors [16], [19], [29], [37] carry no `elfsym.task.dma`
  wi-descriptor rela — those DMA tasks are not work-item heads in
  the reference's enqueue/descriptor-group model).
- **72 B** = the same for 3 descriptors in task.dma.0.1.
- **= 1192 B of section-size delta**, plus the 64-B DEB boundary
  (zdec3 §4) between the golden 852248 and the developer-reachable
  852184. **The mission's "1192 translatable + 64 DEB" is now
  decomposed with zero residual.**
- Same-size content deltas (no size cost, still byte diffs):
  the band ORDER (every small-const relocation addend in the
  surviving relas + the band byte placement), and the
  **embedding-gather DMA descriptor** at queue-0.0 position [16]
  (task52 `embedding.chunked`): the golden emits the 2-D row-gather
  form (width 256 = one embedding row, src dim-1 count 9 stride 0
  with the gather indices supplying the row addresses, dst 64 lines
  x 16 B ... wdst 2048); ours emits a flat 1-D 24576-B read with
  wdst 64 — the first dma.0.0 payload divergence (+3604) is INSIDE
  this descriptor. This is a separate GatherDMA transaction-form
  translation gap, NOT a band-order effect.

## (d) THE zdec2 vpux-diff (the deliverable, honest form)

Not met — neither IDENTICAL (852248) nor the dev-reachable compose
(852184): our blob is 853440 with the first divergence at +353
(inside buffer.Constant, at the band position where the golden's
small-const block starts and our fused const does). The honest
attribution is (c) above: the remaining translatable surface is the
reference canonicalizer's const reordering/dedup behavior (two
pinned events: the post-FuseConstants hoist and the #51 reversal)
plus the reference's late single-creation of the pad-filter zero,
plus the wi-rela grouping model, plus the GatherDMA 2-D form.

## (e) THE NEXT SESSION'S ENTRY POINTS (precise, dump-backed)

1. **The canonicalizer const hooks** — the reference's real
   mlir.canonicalizer moves/reverses/dedups const.Declares at
   pinned sites (post-FuseConstants pipelines.cpp:128; the
   HardwareAdaptation canonicalizer = run #51 of 54). The dump
   method: `scripts/vpux-refdump.sh zdec2 Canonicalizer BEFORE` /
   `AFTER` + the run-by-run order diff (the instrument from this
   session, /tmp/opencode/zdec15_ref_canon_{before,after}.ir). The
   open question is WHICH pattern moves the consts (the EraseTiledInfo
   replaceOpWithNewOp preserves position; the mechanism is in the
   greedy driver's fold/worklist semantics against Const::DeclareOp,
   whose fold returns the content attr — const/ops.cpp:51-54). Any
   translation must keep m4/mnist/rope byte-identical (their const
   orders are reversal-coincident today).
2. **The pad-filter zero's provenance** — created once, LATE, in the
   reference (canonicalizer #48-era); ours twice in EAC
   (expand_activation_channels.rs `padding_filter`). 
3. **The wi-rela grouping** — which DMA tasks are work-item heads in
   the reference's model (golden 0.0: all but [16],[19],[29],[37]).
4. **The GatherDMA 2-D row form** (dma_composer + dma_transaction
   on the gather: the golden's width-256/stride-0-src form).

## (f) perf + the honest state

- **rope**: blob IDENTICAL (66224 B) — green.
- **m4**: blob IDENTICAL (32528 B) — green.
- **mnist-12**: blob IDENTICAL (86000 B) — green.
- **zdec2**: 853440 B, unchanged (this session changed NO pipeline
  code — the deliverable is the corrected root decomposition + the
  instruments; the zdec14 report's next-session entry point is
  superseded by (e)).
- **zdec2 compile perf**: the zdec6 gate GREEN on a quiet host —
  median 0.0205 s (runs 0.019-0.034), well under the 0.1236 bar.
- **tests**: 1040 green, 0 failed (the zdec13/zdec14 load-flap class
  did not fire this session; the parallel gqa agent's forms hold).
- fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens read-only; every cargo invocation through
  scripts/build-sem.sh; nothing over 10 MB in /tmp (the probe names
  are /tmp/opencode/zdec15_*).

## Instruments landed this session

- `tests/zdec15_dbg.rs` — `zdec15_band_order_probe`: the const-band
  walk (slot, bytes, loc, the DMA-task readers with task positions)
  + the full task order dump at the emission entry
  (/tmp/opencode/zdec15_band_walk.txt, zdec15_task_order.txt).
- `scripts/zdec15-dma-dump.py` — the two-blob DMA descriptor +
  applied-rela dump (src/dst symbols, addends, widths, 2-D forms)
  that produced the byte-exact accounting above.
- `scripts/zdec15-band-probe.py` — the band region zero-run
  prober (the golden's [24576,29184) small-const block vs our
  94-K placement).
- The refdump series (FuseConstants / ConvertAsyncOpsToTasks /
  ConvertViewOpsToDeclarations / UnrollSwKernel / MoveDeclarationsToTop
  / ConvertVPUMI40XX2VPUASM / Canonicalizer×54 BEFORE+AFTER) under
  ~/.cache/zeolite/refdump/ — the reversal history.
