# MILE-55 — ROOT 1 LANDED AND CLOSED: the [106] FQ-legality fix plus its four downstream layers landed together, the whole 1.5-GB `buffer.Constant` section is byte-identical to the golden (the const-pool order AND the dequantized payloads), the section ledger 7 → 6; the residue is root 2's barrier machinery alone

**Session**: stage54-adjvpu round 9 (2026-12-23). **Mission**: land the
[106] fix with its downstream layers, then root 2.

## (a) THE LANDED CHAIN — five fixes, one root

Round 8 parked the [106] fix one convergence layer short: with it live,
the walk died at the DHW-38 tiling-strategy guard (an F16-ized q_proj
filter) and the post-SHAVE canonicalizer mass-merged the placeholder
weights tables (−3,101 consts vs the reference's −136). Round 9 traced
both layers to their roots and found they were FOUR MORE BUGS deep —
all in our folds' product typing, none in the CSE/fold semantics
themselves:

1. **The [106] fix verbatim** (`is_legal_fq_op` translated + registered,
   convert_shape_to_4d.rs — the round-8 appendix): the weights FQs
   4-D-ify exactly like the reference ([106] delta +15,107 const.Declare,
   +3,578 IE.Reshape; the FQ cluster + the trailing reshape). The
   verifier-throw arm and the unbounded-shape arm are carried in the
   comment; the static corpus never reaches either.

2. **The AR-const fold's product type** (canonicalizer.rs
   `fold_const_affine_reshape`): the product const is typed at the **AR
   op's own result type** — the REMAPPED per-axis quant
   (IE/IR/ops/affine_reshape.cpp:53-61 `inferElemTypeAffineReshape`;
   GreedyPatternRewriteDriver.cpp:529-531 materializes the folded attr
   at `op->getResultTypes()`), and the transform chain's CastElemType
   args are left UNTOUCHED. The previous code clobbered the product's
   quant with the INPUT's unremapped elem and pushed the remap into the
   last CastElemType arg — a reading of the ConstFoldQuant fixture's
   `type !qElemType / transform !qElemType1` split that the ALIAS
   REGENERATOR produced (both the correct and the inverted semantics
   print identically — the output's first-visited alias lands on the
   result type, the second on the chain arg; the bytes never
   discriminated them). Downstream readers do: with the unremapped
   dim-1 quant on the [2048,128,1,1] fold product,
   convert-to-palletization-lut kept `quantized_dim` = 1
   (NPU40XX/impl/convert_to_palletization_lut_strategy.cpp:94 keeps
   `perAxisType.getQuantizedDimension()` — from the correctly-remapped
   type) and convert-to-mixed-precision's `findQuantizedInput` axes
   gate ({Dims4D::Filter::OC=0}, quantization.cpp:671-681) declined the
   whole 2,969-weights class. The Dequantize chains then survived to
   IE.dequantize-const, whose substrate materialization (the realized
   F16 bytes) fired — 17.3 s and +1.9 GB RSS of F16 windows — where the
   reference appends `#const.Dequantize` symbolically and the
   absorption had already removed the op. With the fix: [185] takes the
   pre-fix delta form (20,147 ops), [193] drops to a 2 ms no-op, and
   the DHW-ENTRY CENSUS GATE PASSES (15,741 ops — the reference's exact
   population; the placeholder-table mass-merge NEVER HAPPENED — the
   tables embed the real per-layer PPE scales again).

3. **The createOrFold CSE identity** (ie.rs
   `create_or_fold_reshape`/`create_or_fold_convert`): the const-input
   fold arms stamp the derived `content_attr` (the base const's
   identity + the transform descriptor — the same model
   `fold_const_declare` uses). Previously the products' `content`
   became the MATERIALIZED Bytes window and the bytes-hash regime
   merged two products of DIFFERENT import consts whose values
   happened to be equal — the LLM's Select zero-bound merged into the
   FQ in_low product, moving the merged const to the wrong pool slot
   (the +1,728 first divergence). With the stamp the import-backed
   bases key on their op identity (the resource-distinctness the
   reference's ContentAttr carries) and never collide; the
   Bytes-backed (pass-created dense) bases keep the byte-equality key
   (the DenseElementsAttr uniquing the reference's own folder key
   rides). The corpus oracle's gqa-rot pair surfaces this honestly:
   two equal-valued products of different import consts now stay
   apart from the 09-cse boundary onward (15 → 16 live consts — the
   reference's own gqa-cse96 dump carries three unmerged
   `tensor<1xf16>` Select_561 consts; the extra const dies before the
   blob, all five corpus byte gates green) — the oracle re-pinned with
   the note.

4. **The const_dequantize blob reader** (ie.rs `const_bytes_at_type`):
   a const carrying the `:549` symbolic-dequantize stamp
   (split_fake_quant's const_dequantized — the round-8 "future reader
   surface" that never had a reader) materializes THROUGH the
   dequantize — the raw storage window unpacked, `(v − zp) × scale`
   per channel, realized at the expressed element — never the plain
   u8→f16 widening (which maps byte 232 to f16 232.0 where the chain
   maps it to (232−124)×6.80e-4). The stamp rides the folds
   (`propagate_storage_elem` + the createOrFold arms copy it) — the
   reference's chain composes the quant casts through every transform.

5. **The stamp-time shape** (`const_dequantize_shape`): the per-axis
   quant dim indexes the STAMP-TIME type (the [1,OC,1,K] 4-D form the
   :549 arm stamps); the AR/Reshape folds preserve the linear element
   order, so the reader computes the channel over the stamp's shape.
   Our first reader version indexed the final [151936,1536] type —
   whose dim-1 names the 1536-axis, applying the 151,936 per-OC
   scales along the wrong axis (e0 matched, e1 was 0x2789 vs the
   golden 0x2887).

**THE RESULT**: `zeolite vpux-diff` — the `buffer.Constant.0.constant`
section (1,522,165,632 B) is BYTE-IDENTICAL to the golden: the pool
order (the [head][A][C] pair order — root 1's round-7 target — and the
Select-bounds band) and every dequantized payload. THE LEDGER: 7 → 6
size-equal sections. The remaining six — `program.managedBarrier`,
`task.dma.0.0`, `task.dma.0.1`, their two rela symtabs, and
`rela.program.workItem` — are root 2's barrier machinery (the
BarrierOptimization merge-choice band: identical pid sequences +
next_same reuse chains, 724 producer-count ±1 shifts, ~823 UPDATE-mask
pid slots one off, the task-176 group-boundary class). Root 1 is
CLOSED.

## (b) THE CONVERGENCE LADDER WALKED (the blob-level evidence)

| run | fix state | first pool divergence | ledger |
|---|---|---|---|
| ds55-run3 | [106]+AR-type | +1,728 (the merged Select/in_low slot) | 7 |
| ds55-run4 | + createOrFold key | +480,832 (C's head — the widened u8) | 7 |
| ds55-run5 | + the dequantize reader | +480,834 (C's element 1 — the axis) | 7 |
| ds55-run6 | + the stamp-time shape | **none — the section IDENTICAL** | **6** |

Each fix peeled one layer: the pool front band converged (run4: the
first 480,832 bytes identical), then C's head (run5: 2 bytes), then
the whole section (run6). The rela.task.dma divergences moved with
them (+544 → +21,672 → the remaining root-2-only offsets).

## (c) GATES

- `vpux_gate_check` 10/10 (the corpus sha `795525b2…c96` EXACT) — run
  after every fix in the chain.
- `vpux_qwen_full_blob_gate --ignored` IDENTICAL (three runs through
  the chain: 809 s / 848 s / 848 s + the final-tree run).
- The full default suite green (1,522 passed; the wave-6 oracle
  re-pinned honestly — its note in tests/vpux-wave6-oracle.txt).
- fmt clean.
- The LLM walk: IE-EXIT / NCE-EXIT / SHAVE-EXIT / DHW-ENTRY census
  gates ALL PASS (the DHW-ENTRY at 15,741 ops — the first time past
  round 7); the DHW walk completes 81 members with no loud stop (the
  DHW-38 guard passes on the quantized filters — the FFN
  `[5984|5952,128,1,1]` U4 pins match, the q_proj-class stays under
  the large-filter threshold at u4 width).
- `ds_shave_exit_gate --ignored`: re-pinned to the 6-section state
  (see the MILE-55 note in the gate).

## (d) ROOT 2 — the remaining six sections (unchanged this round)

The barrier machinery: 6,606 managedBarrier entries with identical pid
sequences + next_same reuse chains; 724 producer-count ±1 shifts; ~823
tasks whose UPDATE-mask barrier pid is one slot off (ours 9/3/13 vs
golden 10/4/14); the task-176 group-boundary class ({0,7} vs {0}).
The divergence is post-CAT: BarrierOptimization's merge choices
(mergeBarriers/canBarriersBeMerged), orderExecutionTasksAndBarriers,
the FIFO trims, or SplitControlGraph's 5000-task blocks. The round-7
instruments stand ready (the windowed BarrierOptimization-logger
ref-trace — WINDOWED captures only; our final-IR barrier dump vs the
golden's reconstructed binding).

NEXT: (1) root 2's barrier-merge root; (2) THE GATE when the ledger
converges.
