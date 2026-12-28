# MILE-54 — the const-pool pair flip ROOT-CAUSED END-TO-END (the [106] FQ-legality miss: our convert-shape-to-4d never 4-D-ifies the weights FQs, so the embed's AffineReshape never exists and member 170's AR-const fold never materializes C at the entry-block front); the fix PROVEN at the IE level (the member-170 exit = C-then-A, the round-7 check ACHIEVED, dump-verified) and parked one convergence layer short (the VPU-stage weights-table CSE class), reverted to keep the tree green

**Session**: stage54-adjvpu round 8 (2026-12-23). **Mission**: close the last
7 differing sections — the const-pool order (root 1) + the barrier machinery
(root 2).

## (a) ROOT 1 — the full mechanism, dump-proven at every step

The round-7 residue: ours emits the const pool `[head 176,960][C: the
466,747,392-B embed_tokens.const_dequantized][A: the 303,872-B
lm_head.scales_f16]` where the golden carries `[head][A][C]` — exactly two
addends swapped, everything else realigned. The round-7 localization (the
member-170 canonicalizer flips the walk order) was the tip; the chain under
it is now proven with the reference's OWN dumps at five boundaries:

1. **The emitter inverts the final-IR const run.** `elf_lowering_const_order`
   (task_sections.rs:1418, the qwen ORDER PILLAR) simulates the reference's
   ELF-lowering canonicalizer: the OperationFolder hoist
   (GreedyPatternRewriteDriver.cpp:843-861 + FoldUtils.cpp:113-172) registers
   every const in walk order and moves each to the block front, REVERSING the
   run. Ours and the reference's both reverse — so the blob difference is the
   FINAL-IR run order: ours `[..., A, C, ...]` (ds53-run1-bt49.ir:5356/5357,
   adjacent), the reference's `[..., C, A, ...]` (its FA-entry
   ds52-ref-fa-BEFORE.ir:5135/5136, adjacent) — the pair at the SAME
   structural slot (between the index const and the norm gamma), swapped.

2. **The reference's C is a FOLD PRODUCT materialized at the entry-block
   front.** At its member-169 exit (ds54-sfq-AFTER.ir:15961) the embed chain
   is `[const(4D [1,151936,1,1536] over the 2-D ui8 base, chain
   [#const.Reshape<[1,151936,1,1536]>, #const.CastElemType<f16>,
   #const.CastElemType<quant>...]) → IE.FakeQuantize(4D) →
   AffineReshape(4D→2D) → Gather]`. At its member-171 exit
   (ds54-ccdd-BEFORE.ir) the chain is GONE: C sits at **line 3 — the very
   front of the block** — typed 2-D F16 with the SAME three-transform chain,
   and the Gather reads it directly. The member-170 canonicalizer's AR-const
   fold fired: the AR folds into the const
   (processFoldResults → tryGetOrCreateConstant,
   FoldUtils.cpp:246-304 — `rewriter.setInsertionPointToStart(&entry)`,
   the materialization at the ENTRY FRONT), the old 4-D const dies
   trivially-dead, and C lands at position 0 — **ahead of A** (A hoisted to
   the front during the same canonicalizer's walk phase; the fold product
   materializes in front of it during processWorklist).

3. **Our C never re-materializes.** Our import carries the embed weights
   2-D (the reshape pre-composed into the const), so our FQ is 2-D and our
   member 169 (split-fake-quant, the `:549` shouldDequantize arm — fired by
   BOTH stacks; `multiZeroPoint` is true for the per-channel-zp embed and
   `asymmetricPerChannelZeroPointSupported` is false at that point —
   buildInitCompilerPipeline stamps it from the option's default false
   BEFORE the IE pipeline, config_option_utils.cpp:37-39) creates the folded
   `const_dequantized` IN-PATTERN at the FQ's body position. No AR exists,
   no fold fires, and our member-170 walk hoist-reversal buries C deep
   behind A (round-7's observed `[A, trio-REV, slices-DESC, C, old150]`).

4. **WHY the reference has the AR: member 106 — `IE.convert-shape-to-4d`.**
   The reference's import is ALSO 2-D (ds54-variadic-BEFORE.ir:777-781 —
   `[Subtract → Multiply(=fq_weights_0) → Convert → Gather]`, no 4-D
   anywhere). Its member 103 creates the FQ 2-D (ds54-cdfq-AFTER.ir:11392 —
   `IE.FakeQuantize(%2D-const, ...)` feeding the Gather directly). Then
   **its member 106 4-D-ifies the whole FQ cluster**
   (ds54-cs4d-AFTER.ir:25265-25290): the weights const + all four param
   consts re-typed 4-D (the `#const.Reshape<[1,151936,1,1536]>`-style chains
   folded in via createOrFold at the FQ's position), a new 4-D FQ
   (`.fq_in`), and **a trailing `IE.Reshape` back to 2-D feeding the
   Gather** — the FakeQuantizeConverter
   (convert_shape_to_4d.cpp:938-995) under the pass's ConversionTarget.

5. **THE MISS**: the reference's target registers
   `addDynamicallyLegalOp<IE::FakeQuantizeOp>(isLegalFqOp)` (:4736,
   predicate at :4292-4305 — legal iff rank==4). OUR translation registered
   `add_legal_dialect("IE")` with **no FakeQuantize entry** — every FQ was
   legal, so our (fully translated!) FakeQuantizeConverter
   (convert_shape_to_4d.rs:909-1019) was DEAD CODE: our [106] declined all
   2,970 weight FQs (its census delta was only `[+608 IE.Reshape, +257
   const.Declare]` — the other converters' products).

## (b) THE FIX, PROVEN at the IE level — then parked

The one-line fidelity fix — translate `isLegalFqOp` and register it in our
target — was implemented and verified:

- **[106]**: our walk 4-D-ifies the embed FQ exactly like the reference
  (TRACE: `[const.reshape_in [1,151936,1,1536], reshape_in_low/high
  [1,1,1,1], reshape_out_low/high [1,151936,1,1], FakeQuantize.fq_in
  [1,151936,1,1536]]`; the member delta `[+15107 const.Declare, +3578
  IE.Reshape]`).
- **[170]**: the AR-const fold fires (our fold materializes the 2-D product,
  loc `...fq.reshape_out.affine_reshape`), and our canonicalizer's next
  walk hoists it to the front: the member-170 exit const run reads
  `[C, A, lm_head trio, slices...]` — **C at position 0, A at position 1 —
  the round-7 check ("the member-170 exit order must be C-then-A")
  ACHIEVED** (ds54-fix-ie170.ir line 1 + the TRACE order).
- **The IE exit**: the pair lands `[..., q_proj-reorder consts, C(6114),
  A(6116), norm-gamma, gamma-DESC, ...]` — exactly the reference's slot and
  order (its `[..., C(3060), A(3061), norm-gamma, ...]`), and the
  **IE-EXIT CENSUS GATE PASSES** (12431 = 12431 — the 4-D-ification is
  census-neutral, as the reference's own convergence proves).
- **The corpus wall held**: `vpux_gate_check` 10/10 (the corpus sha
  `795525b2…c96` EXACT) with the fix live.

**THE PARK**: with the fix, the walk diverges at the VPU stage. At the SHAVE
exit our const population MATCHES the reference (6,231 both), but our
post-SHAVE stage canonicalizer collapses **-3,101** consts where the
reference's own canonicalizer folds **-136** (its 6,095-const DHW entry).
The new `ZEOLITE_DEBUG_CSE_MERGE` instrument (committed) names the class:
our folder CSE merges **2,295 byte-identical `[1536,1,1,4]xI32`
o_proj-class weights-table consts onto one** (+335 q_proj-class + the
4×2,967 splat-param classes) — the placeholder tables
(create_weights_table_data: weightPtrOffset=0, the shape-derived step, the
shared per-OC scales) are byte-equal across the K-split tiles, and our
bytes-hash CSE key (content_attr_of's DENSE-ATTR regime) merges them; the
reference keeps all 2,969 distinct (its DHW-entry census proves it). The
run then stops at the DHW-38 pinned-signature guard with an F16-ized
q_proj filter (`[2048,128,1,1] F16` where the pinned FFN class is
`U4 [5984,128,1,1]`) — a second downstream layer: our VPU-stage folds
materialize the [106] chains' dequantized form where the reference keeps
the quantized form. **The fix was REVERTED to keep the tree green** (the
LLM walk must not die at DHW 38); the mechanism, the one-line change, and
the two named downstream layers are the ladder below.

## (c) THE LADDER for the next round (ranked, with the evidence pointers)

1. **Land the [106] fix together with its downstream convergence** (the
   one-line `isLegalFqOp` translation + registration — see (a).5; the diff
   is recorded in this report). The two layers to close first:
   - **The weights-table CSE class**: our post-SHAVE canonicalizer merges
     the byte-identical placeholder tables; the reference keeps 2,969
     distinct. Decide with the reference's own DHW-entry dump (probe
     filter `ConcatRepeatingBlocksOutlining` ORDER=BEFORE — its
     post-canonicalizer DHW entry; our side: `ZEOLITE_DSIE_SHAVE_DUMP`)
     whether the reference's table identity is resource-like (per-tile
     ContentAttr setup — then our create_tensor_from_table_data
     (nce_sparsity.rs:544) must stamp a per-op resource key, not leave the
     bytes-hash arm to catch it) — NOTE the zdec2 corpus pins the
     OPPOSITE for its own tables ("canonicalizer-merged to ONE source per
     kind", the qk/pv pairs) — so the discriminator must be found, not
     assumed; the zdec2 tables merge in the reference too.
   - **The F16-filter class**: our VPU-stage folds materialize the
     [106] chains' dequantized form (the q_proj K-split filter surfaces
     F16 [2048,128,1,1] at DHW 38 where the pinned class is U4
     [5984,128,1,1]); find the fold whose chain-materialization legality
     diverges (the reference's ContentAttr compose declines over the
     [Reshape, CastElemType] chains where ours materializes — the
     const_transforms.rs compose engine's decline arms), then re-verify
     the pinned tiling signatures (they were pinned on the pre-fix forms).
2. With both layers closed, the DHW-entry census must re-close at 15741
   (the pre-fix state matches it exactly), and the blob's const pool
   should flip to the golden's `[head][A][C]` — the buffer.Constant +
   task.dma rela symtabs converge with it (3 of the 7 sections).
3. **ROOT 2 (not reached this round)**: the BarrierOptimization
   merge-choice band (managedBarrier + task.dma word[8]) — the round-7
   instruments stand ready (the windowed BarrierOptimization-logger
   ref-trace; our final-IR barrier dump vs the golden's reconstructed
   binding).

## (d) GATES

The tree is at the round-7 blob state (the [106] fix reverted; the only
code change is the env-gated `ZEOLITE_DEBUG_CSE_MERGE` instrument — a
debug print inside the folder's CSE arm, zero behavior change):
`vpux_gate_check` 10/10 (the corpus sha
`795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
EXACT); the full default suite green (67 test binaries ok); the qwen
full-blob gate IDENTICAL (1 passed, 887 s, on the final tree); the
`ds_shave_exit_gate --ignored` PASS (1 passed, 908 s — the full census
ladder + the blob/section pins hold, the blob byte-identical to the
round-7 state); fmt clean. THE LEDGER:
**7 size-equal sections, unchanged** (the round-7 state — both roots
root-caused, root 1 to the exact line, neither landed).

## (e) THE REFERENCE DUMPS this round produced (all under refdump/ds-ie/)

- `ds54-variadic-BEFORE.ir` — the reference's IMPORT exit (2-D, the
  Subtract/Multiply WD-chain, no FQ, no 4-D).
- `ds54-cdfq-AFTER.ir` — after convert-dynamic-dequantize-to-fake-quantize
  (the 2-D FQ created; the Gather reads it directly).
- `ds54-cs4d-AFTER.ir` — after convert-shape-to-4d (THE 4-D FQ CLUSTER +
  the trailing IE.Reshape — the AR's birth).
- `ds54-pazp-BEFORE.ir` — entering ProcessAsymmetricZeroPointsForMatmul
  (the [4-D const + 4-D FQ + AR] chain intact at member 168's entry).
- `ds54-sfq-AFTER.ir` — after SplitFakeQuant (the `:549` product at the
  FQ's body position, 4-D, + the dead FQ-param leftovers: 15,004 consts).
- `ds54-ccdd-BEFORE.ir` — entering convert-const-dyn-deq-to-dequantize
  (member-171 exit): **C at line 3 — the front** — the AR-fold product
  materialized by member 170's canonicalizer.
- The our-side dumps: `ds54-ie-ie169.ir`/`ds54-ie-ie170.ir` (the pre-fix
  member states), `ds54-fix-ie{106,169,170,173}.ir` + `ds54-fix2-ie266.ir`
  (the post-fix states — C at position 0 at [170], the pair C-then-A at
  the IE exit), `ds54-shave.ir` (the post-fix SHAVE exit — the 6,231-const
  state that matches the reference), and `ds54-merge.err` (the CSE-merge
  trace — the 15,274 merges, the mass-merge classes named).

NEXT: (1) the [106] fix + the weights-table CSE discriminator + the
F16-filter fold legality — the const-pool convergence; (2) ROOT 2's
barrier-merge root; (3) THE GATE when the ledger converges.

## APPENDIX — the reverted fix, verbatim (re-apply with the two downstream layers)

In `src/vpux/passes/convert_shape_to_4d.rs`, (1) after `fn is_4d_legal_op`:

```rust
fn is_legal_fq_op(ctx: &IrContext, op: OpId, _conv: &TypeConverter) -> bool {
    // isLegalFqOp (:4292-4305). The FQ preserves shape (the in != out
    // arm is a verifier throw, not a decline — every FQ this pass sees
    // has equal input/output shapes); an unbounded shape above 4D
    // cannot reify its merge axes and is kept unchanged (:4300-4303);
    // otherwise legal iff the rank is already 4.
    let od = ctx.op(op);
    let in_shape = ctx.value(od.operands[0]).ty.shape.raw();
    let out_shape = ctx.value(od.results[0]).ty.shape.raw();
    let _ = out_shape;
    if in_shape.len() > TARGET_TENSOR_DIM
        && od
            .operands
            .iter()
            .any(|&v| ctx.value(v).ty.shape.is_dynamic())
    {
        return true;
    }
    in_shape.len() == TARGET_TENSOR_DIM
}
```

(2) inside `build`'s target table, after the `["LSTMSequence", "FakeConvert",
"ReverseSequence", "RMS"]` group:

```rust
// isLegalFqOp (:4292-4305) — without this entry the IE
// dialect-level legality above keeps every FQ legal and the
// FakeQuantizeConverter never runs (the weights FQs stay at
// their imported rank instead of the 4-D form + the trailing
// reshape the reference builds).
target.add_dynamic_op(OpName::new("IE", "FakeQuantize"), Box::new(is_legal_fq_op));
```

With only this change: the IE-exit pair order converges (verified), the
corpus gates hold (verified), and the walk dies at DHW 38 — the two layers
in (c).1 must land with it.
