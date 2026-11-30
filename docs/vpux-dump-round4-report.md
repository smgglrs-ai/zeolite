# vpux dump-derived round 4 — ConvertBatchedLayerTo1N lands, the MemPermute collapse is re-owned to the MemPermute canonicalization patterns, AdjustConvolutionInputShape + the IC-pad blocker resolve (2026-11-30, branch stage25-r4)

The dump-derived IE-tail session, round 4: the round-3 pinned queue
worked in order, every item verified against a live `vpux-refdump.sh`
pair at the exact pipeline position (per-section counting throughout,
per the round-3 tooling correction). The round's headline: the root
owner lands and the composition gate MOVES — zdec2 now walks the
reference's own chain through the MemPermute collapse (MP 48→6 /
PC 24→31, the reference's exact exit numbers) and the qk/pv IC-pad
blocker is RESOLVED. Two round-3 findings are CORRECTED by fresh
ground-truth dumps (see (b)).

## (a) Per-pass status (this session)

| pass | citation | status |
|---|---|---|
| ConvertBatchedLayerTo1N (member 232, 751 l) | convert_batched_layer_to_1n.cpp | **TRANSLATED + WIRED** — the full conversion structure: the ten dynamically-legal classes (isLegalGeneric :499-510, isLegalConvOp :512-518 + isLegalConvToGroupConv :63-80, isLegalGroupConvOp :520-527, isLegalPoolOp :529-550 + isIdentityPooling pooling_utils.hpp:19-60, isLegalImplicitOp :552-569, isLegalEltwiseOp :571-600 incl. the Multiply ScaleShift arm) + the BaseLayerConverter generic path (:103-169: createTransposeForLayerInput :82-97 with the dimPos-swap perm, the value-keyed IRMapping of :148-169, the clone + per-family inferReturnTypes, the output transpose) + the layer-specific arms (eltwise ShapeCast :192-273, pool identity AR wrap :292-334, implicit AffineReshape wrap :606-681, conv input==filter :356-372); the GroupConv route (:374-414) + GroupConvLayerConverter (:421-493) LOUD — no corpus op carries the forms. VERIFIED vs the live pair at the exact position (docs/data/zdec2-ConvertBatchedLayerTo1N-{BEFORE,AFTER}.ir): T 6→40, all 17 convs in (d2,d1,d0,d3) pairs; mnist-12 gate-proven no-op |
| IE.MemPermuteOp::getCanonicalizationPatterns + fold | mem_permute.cpp:706-712, :733-745 + permute_infer.hpp:19-61 + permute_utils.cpp:12-38, :61-67 | **TRANSLATED into the canonicalizer** — FuseMemPermutes, FusePermCastAndMemPerm, FuseMemPermuteAndPermuteQuantize (the composed mem_perm f_total(i) = f_prev(f_cur(i))), ConvertToPermuteCast (isTrivialMemPermute), the identity fold. **THE ROUND-4 RE-OWNING**: these patterns — not the MemPermute-positioning passes — own the reference's MP population collapse (see (b)); our canonicalizer at the :311 site now produces MP 6 / PC 31, the reference's exact numbers |
| AdjustConvolutionInputShape (member 278, 1547 l) | adjust_convolution_input_shape.cpp | **TRANSLATED (the corpus surface)** — ReshapeConvInput\<Convolution\> (:431-791, favorLargerHeight=true, preferredSpatialAlignment=4) with every gate + the ShapeCast-reuse arm (:676-709) + expandDimToReshape (:464-495). VERIFIED vs the live member-278 pair: all 17 convs wrapped, AR 27→61. OPTION-GATED ARMS honestly scoped: the softmax search :583-623 (preferredSpatialAlignment==4 at the IE position — SetTargetIndependentPassOptions runs later, in the VPU pipeline), the tile search :731-752 (numTiles==1), the DIMENSION_LIMIT arm; the DW/Add/halo/expand patterns = recorded scoped gaps (no corpus forms) |
| padConvFilter's non-const IC paths | expand_utils.cpp:133-252 | **TRANSLATED** (expand_activation_channels.rs) — generateZeroConst + concatWithZeroConst (:164-193, the zero-pad split at the conv input Slice's channel offset) + the 1-dim and 2-dim non-const arms (:234-252). **THE QK/PV IC-PAD BLOCKER RESOLVED**: the non-const qk/pv filters now pad through 2 zero-const Concats (the reference's exact count) instead of failing loudly |
| MovePermutePostEltwise / PropagateMemPermuteBeforeOp / ThroughEltwise / AdjustAroundOp / MemPermuteProcessing (members 262-295) | the round-3 tail list | **DUMP-PROVEN NO-OPS except two**: MovePermutePostEltwise, PropagateMemPermuteThroughEltwise, AdjustMemPermuteAroundOp carry IR-identical before/after pairs on zdec2 (docs/data/zdec2-*-{BEFORE,AFTER}.ir); PropagateMemPermuteBeforeOp FIRES on the 2 qk chains; MemPermuteProcessing owns the final MP 6→2 / PC 31→37 collapse (a 196-line diff). Both remain the round-5 head items |
| propagate-transpose (member 241) | pipelines.cpp:221 | wired at its PINNED position in the oracle (the wave-6 stage-list omission corrected — it was a no-op when pinned): with it, our T entering t2pc is 28 = the reference's own number |

## (b) THE COMPOSITION CHAIN — ours vs the reference, per position (all counts per-section live dumps)

| position | reference | ours (after this session) | verdict |
|---|---|---|---|
| entering 232 (BEFORE) | T 6 | T 6 (13d) | match |
| 232 AFTER | T 40 | T 40 (13e) | **match** |
| entering t2pc (245) | T 28 | T 28 (15-canon, via 14a propagate-transpose) | **match** |
| entering ConvertToMemPermute (258) | R 46, PC 24, PQ 2 | R 48, PC 24, PQ 2 (21-canon) | match modulo the +2 reorder delta (upstream optimize-reorders divergence) |
| ConvertToMemPermute AFTER | MP 46, PC 24, PQ 2 | MP 48, PC 24, PQ 2 (23) | same modulo +2 |
| the :311 canonicalizer AFTER (the collapse) | **MP 6, PC 31, PQ 2** | **MP 6, PC 31, PQ 2** (23b) | **MATCH — the round's gate** |
| member 278 AFTER | AR 27→61 (all 17 convs wrapped) | AR 31→65 at 23j (all 17 wrapped) | match modulo the AR baseline delta |
| pre-ConvertIEToVPUNCE (the exit form) | 17 conv / 4 Add / 2 MP / 37 PC / 43 AR / 2 Concat / 2 Expand / 2 MaxPool / 2 Reshape / PQ 0 | 17 conv / 4 Add / 6 MP / 31 PC / 59 AR / 2 Concat / 9 Expand / 0 MaxPool / 7 Slice / 4 ShapeCast / PQ 2 (23o) | classes match; the residual collapse is re-owned (see (c)) |
| ConvertIEToVPUNCE | 13 NCEConvolution + 4 NCEEltwise (23 DPU tasks) | STAGE-FAILED at PermuteQuantizeToNCEPermute (cross-tree conversion/ gap — the reference's own tail eliminates the 2 PQs BEFORE this pass) | blocked on (c) items 1-2 |

mnist-12: 13e no-op, 24 converts fully (3 VPU.NCEConvolution + 2
VPU.NCEMaxPool = the dump's exit composition, unchanged), 25 converts
the views — no regression. zattn-m4 / rope / gqa-rot: unchanged (no
batched convs; the canonicalizer's new MemPermute patterns only fire
after convert-to-mem-permute).

## (c) The residual list (the round-5 queue, pinned order)

1. **PropagateMemPermuteBeforeOp** (member 265) — fires on the 2 qk
   chains (the live pair shows MP→AR→PermuteQuantize rewritten to
   MP→AR→PermuteCast); eliminates the 2 PQs.
2. **MemPermuteProcessing** (:333-341 — the rewriter executor +
   ConvertMemPermuteToOp) — the final MP 6→2 / PC 31→37 collapse.
3. The remaining form deltas on the exit composition: Expand 9 vs 2,
   Slice 7 vs 0, AR 59 vs 43, ShapeCast 4 vs 0, and the reference's
   2 MaxPool + 2 Reshape (the softmax scale-table / identity-pool
   route — the owner is to be dump-identified in round 5).
4. The +2 reorder delta entering ConvertToMemPermute (upstream
   optimize-reorders family).
5. PermuteQuantizeToNCEPermute (cross-tree, conversion/) — likely
   never fires once item 1 lands (the reference has PQ 0 at the
   conversion).
6. OptimizeSliceExpand's remaining ~20 patterns + the LeakyRelu PPE
   callback + the cross-tree items (unchanged from round 3).

## Finding corrections this round (recorded against the round-3 report)

- The round-3 "R=0 + PC 24 entering ConvertToMemPermute" was a
  miscount: the true per-section value is **R=46, PC 24, PQ 2** (the
  fresh docs/data/zdec2-ConvertToMemPermute-BEFORE.ir). The chain was
  right; the number was not.
- The round-2/3 attribution of "the softmax-pad machinery" to member
  278 is CORRECTED: the softmax search (:583-620) is option-gated OFF
  at the IE position (preferredSpatialAlignment == 4 there;
  SetTargetIndependentPassOptions runs later, in the VPU pipeline) —
  zdec2's softmax forms pre-exist the pass in the member-278 BEFORE
  dump. The true owner of the softmax/MaxPool forms is item (c)3's
  round-5 investigation.
- The MemPermute tail is re-owned a second time: the 46→6 collapse is
  the **MemPermuteOp canonicalization patterns**, not the positioning
  passes (3 of the 4 positioning passes are dump-proven no-ops on
  zdec2).

## What the byte gate inherits

The `zeolite blob` sha256 (795525b2…c96) is UNCHANGED. The
golden-blob byte equivalence now inherits, in order: the remaining
MemPermute tail (PropagateMemPermuteBeforeOp + MemPermuteProcessing —
the MP 6→2 / PQ 2→0 collapse), then the exit-form deltas (the
Expand/Slice/AR/ShapeCast cleanup + the 2 MaxPool/2 Reshape forms),
then the ConvertIEToVPUNCE re-derivation on the now-complete
17-conv/4-Add population (the 23-DPU-task composition the golden blob
serializes), then the NCE bufferization patterns, then the ELF
lowering. 792 lib tests green (17 suites), fmt, goldens untouched.
