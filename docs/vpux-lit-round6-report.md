# lit findings round-6 — the status report

**Session:** LIT ROUND-6 (stage50-lit6, commits `d1a1f2c` + `06b1d63`
+ `b943369` + `b41b1ff` + the round report). **Mission (fronts in
order):** the portability climb — the tsv's top unsupported forms,
each parser class closed unlocking hundreds-to-thousands of the
unsupported cases as free test coverage — then the new families (the
transpose sibling + the 50XX+ variant).

## (a) The parser classes closed — TEN classes, each with citations

| # | Class (the form, where it lives in the tree) | Cases unlocked | Closed by |
|---|---|---|---|
| 1 | **THE MODULE WRAPPER** — `module [(@sym)] [attributes {...}] {` (the tsv's #1 class: ~3300 splits rejected on the bare `module` token; `module @VPU.SW` nested symbols) | +127 parse-ok, 502 reclassified | `module_header_complete` (only the body `{` open, the final `{` never following the `attributes` keyword; `<>`, `()`, `[]` balanced; `->` is not a closing angle) — the wrapper is TRANSPARENT (contents parse as top-level items, the closing `}` consumes at module depth, nested modules nest), the printer re-emits the verbatim header + closing brace with the affine-map aliases ABOVE it (mlir top-level alias placement). LitSplit gains `module_header`. |
| 2 | **THE SPACE-BEFORE-PAREN** — `IE.Concat (%1, %3)` (the pretty printers emit a space after the op name) | 182 malformed closed | the paren position comes from `find('(')`, not the name length. |
| 3 | **THE PRETTY-ASSEMBLY RIDERS** — extra printed operands between `)` and the attr dict (`VPU.NCE.Convolution(..) rawFilterShape [16, 16, 1, 1] {..}`), sigs led by `->` with no `:`, and TRAILING top-level regions after the result types (`... -> ty { VPU.DPU.Workload ... }`) | ~560 (the VPU.NCE.* Convolution/Eltwise/MaxPool/Permutex/AveragePool/DepthConvolution/MatMul family) | `lit_extra`/`lit_region` verbatim capture + in-place re-emission; `split_trailing_region` (the region's `{` at zero angle depth — type layout dicts nest inside `<>`; unit-tested incl. the `->` arrow non-closing rule). |
| 4 | **THE FUNC-CLOSE VS REGION-CLOSE BUG** (the biggest single unlock, found by the new unit tests) — a region-carrying op's closing `}` line terminated the FUNC while the statement was still unbalanced, truncating it (the root cause of the 192-case `unbalanced attr dict` storm) | the enabler for #3's numbers | a `}` line closes the func only when no statement is mid-join (`stmt.is_empty() || balanced(&stmt)`). |
| 5 | **REGION OPS CLASSIFIED HONESTLY** — `IE.If then_branch : { ^bb0.. }`, `scf.for iter_args`, `linalg.generic`, `IE.CodeGenCapsule` | ~800 malformed → Unsupported (`region op: NAME` — the portability ladder's next-rung map) | `stmt_has_region_body` (SSA assignments/`^bb`/`yield` inside the brace-delimited body — only the matched body, so a following `inputs(%x : ty)` clause does not trip it). Valid mlir is never Malformed. |
| 6 | **THE IE/VPU.ShapeCast INPUT FORM** — `{shape = [...]} inputs(%x : ty) -> ty` (shape_manipulation.td IE_ShapeCastOp — the round-5 print arm's mirror) | 130 | dedicated parse branch (`shape` → `shape_value` IntArray), the printer arm extended to the VPU dialect. |
| 7 | **OPERAND ANNOTATIONS** — `%x : ty` typed operands and `%x as %y: ty` region captures inside operand lists | ~144 | stripped in the general path (the type derivable from the value; the capture binds in a region we do not model). |
| 8 | **BARE SCALAR TYPES + THE FUNC-HEADER RULE** — `index`/`i32`/`f16` args and rets (the ShaveCodeGen shape funcs, ~350 cases' blocker), the `attributes {...}`-spanning headers, the DECLARATION form (no body), `func.func nested @sym` | +156 | a non-tensor type parses as a RANK-0 NdType (`index` → I64); `scalar_spellings` — a SEPARATE learned table from the tensor spellings, so a split mixing `tensor<..xi64>` and `index` prints each correctly; the header join uses `module_header_complete` (an `attributes {` line does not complete the header; the DECLARATION completes only when the return type is present — the guard that keeps a mid-join header whose `->` rides a continuation line joining, the regression the transpose.mlir family gate caught); declarations ride the verbatim `-> ty attributes {...}` tail. |
| 9 | **SPACE-FORM CUSTOM ASSEMBLIES** (no operand parens) — `arith.constant 1 : i32`, `VPU.Slice %input [offs] [sizes] : ty to ty`, `VPU.Empty : ty`, `Shave.ExternalKernel "name"`; RESULT-ONLY SIGS — `tensor.empty() : ty`; the MULTI-LINE RETURN (the 16-tuple ShaveCodeGen returns); the `->`-SEPARATED space forms — `VPU.StorageElementTable {attrs} -> ty` | ~400 | `parse_space_form_op`: the rider between the name and the top-level `:`/`->` rides verbatim (`lit_rider`), its SSA tokens bind as operands (original names in order on `lit_rider_names`; the printer RENUMBERS them per MLIR semantics), the sig is the result type (`X to Y` takes Y); result-only sigs in the paren path too; a bare `return` continues joining until the operand list closes. |
| 10 | **THE SCAN'S MALFORMED HISTOGRAM** — `ZEOLITE_LIT_MALFORMED=1` on the ignored portability scan records the malformed reason classes with per-class examples + context snippets (the `arg`/`op stmt`/`alias line` classes the next rungs climb; the arg and split_commas errors carry their offending text) | tooling | the ranked-rung map this round climbed by. |

## (b) The portability number before/after

| | round-5 | round-6 | delta |
|---|---|---|---|
| parse-ok | 6247 (44.8%) | **7363 (52.8%)** | **+1116 (+8.0 points)** |
| unsupported | 5968 (42.8%) | 5752 (41.2%) | −216 (net: ~800 reclassified honest, ~590 promoted) |
| malformed | 1735 (12.4%) | 835 (6.0%) | **−900 (−52%)** |

`docs/data/lit-portability.tsv` regenerated after every entry. The
remaining top forms: top-level form 978 (the declarative dialects —
`net.NetworkInfo`, `config.Resources`, `VPURT.SW.Runtime`), const
content form 133, alias form 130, type 99, region op 99 — plus the
212-case `#-}` class (Hostcode2Bytecode: the lit files are HASKELL
source, never mlir — permanently out of scope).

## (c) The new families' status tables

| Family | cases | pass | findings |
|---|---|---|---|
| convert-to-scale-shift | 38 | 38 | 0 (complete) |
| propagate-affine-reshape (+ the 50XX+ variant, ported this round) | 98 | 97 | 1 — `pattern-divergence:DoNotSwapAffineReshapeMultiplyAlignedWithHWConsumer` (our Multiply swap fires where the reference declines on the NCE-HW-consumer alignment — the 50XX+ platform condition our decline rule does not model) |
| **propagate-affine-reshape-transpose (NEW — the round-5 named sibling)** | 7 | 1 | 6 — ONE class family: the reference's `propagate_transpose_affine_reshape_common` driver collapses the Transpose+AffineReshape LAYOUT PAIR backward through the consumer chain (AvgPool/Gelu quant sandwich, Add with Select/Convert inputs, the SDPA-shaped SoftMax chain, Add+Concat with block-arg input); our passes leave the pair in place or reorder differently. Per-case reason classes in `tests/lit/propagate_affine_reshape_transpose_table.rs`. |
| fuse-rms-norm | 59 | 59 | 0 (complete) |
| ie-canonicalize | 62 | 62 | 0 (complete) |

**259 recorded rows across five families** (was 194 across four). The
transpose family rides the real pass chain
(PropagateAffineReshapePass + PropagateTransposePass +
CanonicalizerPass, matching the reference's RUN line); the harness
gained `family_gate_min` (the 7-case sibling legitimately sits under
the default-20 case floor — the big families keep it).

## (d) The next entry points

1. **THE 214-CASE `arg: index (in: index, index)` MYSTERY** — the
   arg_list IS a return tuple for some header shape not yet
   root-caused (the enriched error now carries the context snippet;
   the ShaveCodeGen shape-func files are the specimens). The single
   biggest recorded malformed class.
2. **The transpose family's 6 findings** — all one driver:
   `propagate_transpose_affine_reshape_common.cpp`'s layout-pair
   collapse. The substrate's PropagateTransposePass exists; the pair
   interaction patterns are the work.
3. **The top-level declarative forms** (978): `net.NetworkInfo`,
   `config.Resources`, `VPURT.SW.Runtime`, `config.PipelineOptions` —
   each a skip-or-model decision; skipping the inert config blocks
   alone would unlock their wrapped funcs.
4. **The remaining print/fold classes**: const content form 133
   (array/sparse content), alias form 130, type 99 (memref and the
   `!VPURT.Barrier`-class non-tensor results), the VPU/VPUIP
   element-type aliases (!DistributedBuffer & co).
5. **The corpus-fidelity debts stand** (round-5's list) plus a new
   one: nested modules print only the OUTERMOST wrapper (the inner
   `module @VPU.SW` header/braces are transparent on print — scan
   fidelity only, no gated family depends on it).

## Gates

- `cargo test` **1339 green** (was 1336 at round-5's close).
- `cargo test --test vpux_lit_check` **5/5 families green** — css
  38/38, propagate 97/98, propagate-transpose 1/7 (6 recorded
  findings), fuse-rms 59/59, ie-canonicalize 62/62.
- `cargo test --test vpux_gate_check` 10/10 — the five byte gates +
  the streaming twins + the ladder green at every batch.
- `zeolite blob` sha256
  `795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
  EXACT (fresh paths, re-verified after every entry).
- fmt clean. All builds through `scripts/build-sem.sh`.
