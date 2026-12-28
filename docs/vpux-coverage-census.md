# The full-compiler coverage census (stage38-gapcensus)

**The honest audit of where the 5/5 byte-equivalence actually stands
against the WHOLE reference compiler.** The corpus equivalence claim is
true and gated (all five entries byte-identical, `vpux_gate_check`), but
the corpus never carried the full LLM op surface — this census measures
the gap. Every number below is machine-derived by the committed scripts
and reproducible; nothing is hand-counted.

## 1. Method + reproducibility

```
python3 scripts/vpux-census-supply.py     # the reference surface -> docs/data/census/supply-*.tsv
zeolite vpux-census                       # OUR registry inventory -> docs/data/census/demand-passes.tsv
python3 scripts/vpux-census-diff.py       # the classification    -> docs/data/census/coverage-*.tsv + summary
```

- **Supply** = the pinned reference checkout (`npu_compiler` @ 0ce4ad625,
  compiler id `fb82376a2ea`). Ops from the tablegen dialect trees; passes
  from a TEXTUAL call-graph walk of the NPU40XX **default-hw-mode**
  pipeline (the eight roots: `DefaultHwStrategy::buildPipeline`'s seven
  phases through `DialectPipelineStrategy40XX<DefaultHWSetup40XX>` +
  `BackendPipelineStrategy40XX::buildELFPipeline`), every `create*Pass`
  mention resolved through the `passes.td` constructor map (string and
  `[{ code }]`-block constructors, plus the hand-written factories each
  pinned by citation). Option-gated members are INCLUDED (marked
  `gated`). The script FAILS LOUDLY on any unresolved symbol — zero today.
- **Demand** = `zeolite vpux-census`: the six pipeline phases our chain
  assembles, entry by entry, with the registry's OWN classification
  (translated / noop-proven / noop-analysis / noop-option-off /
  noop-root-absent / gap) — statuses are never hand-assigned.
- **Diff** = mechanical name matching with a stated normalization
  (CamelCase↔kebab, `X2Y`→`X-to-Y`, a pinned alias table, a ≥10-char
  prefix fallback for our registry's occasional abbreviations), plus a
  name-drift detector (`demand_names_not_in_supply` in the summary — 46
  entries today, all sub-pipeline structural markers or non-canonical
  gap ids, listed in the JSON).

## 2. The supply side (the reference compiler, measured)

| Axis | Count | Source |
|---|---|---|
| dialect ops, all dialects | **952** (IE 237, VPU 262, VPUIPDPU 83, VPUIP 37, VPUMI40XX 23, Bytecode 110, …) | `supply-ops.tsv` |
| pass DEFS in all `passes.td` | 621 | `supply-summary.json` |
| passes REACHABLE from the NPU40XX default-hw pipeline | **533** unique (678 mentions, 145 mentions option-gated, 59 builder functions walked) | `supply-passes.tsv` |
| conversion pattern classes (`conversion/` cpp+headers) | 162 (+ 138 `patterns.add` sites) | `supply-patterns.tsv` |
| serializer forms (ELF relocations / section types) | 32 / 10 | `supply-elf-forms.tsv` |

## 3. The demand side (our translation, measured)

The registry carries **421 entries** across the six assembled phases:
139 translated, 9 translated-emitter (stage38-regdebt — the
emitter-implemented class, see §4.5), 54 noop-proven, 22
noop-root-absent, 5 noop-analysis, 1 noop-option-off, 191 loud gaps
(`demand-passes.tsv`). Two reference phases are not assembled at all
on our side (initializePipeline / buildDebatcherPipeline — their
members appear only as ABSENT below).

## 4. THE VERDICT — every supply pass classified (533 unique)

> **FORWARD-PATH REFRESH (2026-12-28):** the committed census files are the
> current machine state — supply-matched translated **169 (31.7%)** (the
> LFM campaign's `IE.adapt-odu-permute` landing from its recorded-gap slot
> is the mover since the stage54 refresh's 168/31.5%),
> translated-emitter 10, proven no-ops 61 (39 noop-proven + 19
> noop-root-absent + 3 noop-analysis), covered-in-some-form **45.8%**,
> **gap 141 (loud)**,
> ABSENT **148** (the silently-absent class; the gated-dead split is in
> `coverage-summary.json`). **buildAdjustForVPUPipeline is FULLY
> translated** — the first reference builder at complete coverage
> (rounds 1-3: the pad, resize, transposed-conv, d2s/s2d and
> groupconv-to-conv families). The stage38 numbers below are the
> point-in-time original (the doc's audit trail; the tables in
> §4.5-4.7 describe that snapshot's batches). The movement this round: the
> AdjustForVU pad family (4 passes) ABSENT → translated, and the
> grouped markers split into per-member supply-named rows.

| Class | Count | % | Meaning |
|---|---|---|---|
| **translated** | 89 | **16.7%** | a real Pass impl runs in our pinned pipeline |
| **translated-emitter** | 9 | 1.7% | the member's logic is implemented in the byte-gated blob EMITTER (`elf_out/**`), registered via the `BackendEntry::Emitter` marker — pipeline-time no-op by design, behavior proven by the five full-blob gates (stage38-regdebt) |
| **implemented-unregistered** | 3 | 0.6% | census-heuristic FALSE matches, audited stage38-regdebt: `IE.adjust-convolution-shape` (the .cpp is cited only inside mem_permute_processing's recorded-gap list), `locverif.start-location-verifier` (the generic `passes.cpp` basename match), `ELF.handle-alignment-requirements` (shave_resources.rs borrows one constant, :26 — no pass implementation) |
| **proven no-op** (proven/analysis/option-off/root-absent) | 70 | 13.1% | executable or structural no-op proofs (the fire-analysis tables) |
| **loud gap** | 152 | **28.5%** | the `UntranslatedPass` marker — errors loudly if ever reached |
| **silently absent** | 210 | **39.4%** | in the reference pipeline, NO marker on our side — **the dangerous class** |

**Covered in some form: 32.1%. Not covered, loudly: 28.5%. Not covered,
silently: 39.4%.** Of the 210 silently-absent, **65 are option-gated
mentions** (dead under the golden-config resolution — e.g. the entire
low-precision/FQ family), leaving **145 unconditionally-reachable
members with no marker at all**. Ops: **972 of 972 mnemonics
REGISTERED (100% — the vocabulary phase COMPLETE, stage39
opsie/opsvpu/opsrest: every supply def of every dialect is a registry
DEFINITION with citations)**; **131/972 modeled** ("modeled" =
referenced by our IR/pass code; an upper bound on translated, see
`coverage-ops.tsv` — the per-dialect table in §4.7; the scanner
semantics were unified by stage39-opsrest: REGISTERED counts every
registration form, MODELED counts references only); the per-op
verifier/builder surface is the machine-recorded follow-up
(`*-behavioral-followups.tsv`).
Serializer forms: **32/32 relocations and 10/10
section types — fully covered** by the 1:1 wave-5 `vpux_elf` writer (the
roundtrip gate). Conversion patterns: 141 `RewritePattern` impls on our
side vs 162 reference classes (count-comparable only — no per-pattern
mapping yet, a recorded follow-up).

### 4.5 The stage38-regdebt flip audit (the 19 implemented-unregistered rows)

Every one of the 19 census rows audited module-by-module before any
flip; 16 flipped, 3 left as gaps (honest-milestone — the census's
file-citation heuristic over-matched):

| Verdict | Members |
|---|---|
| **flipped gap→pass** (7, registry slots in `passes/ie.rs`) | IE.adjust-input-shape, IE.convert-precision-to-i32, IE.fuse-scale, IE.propagate-mem-permute-before-op, IE.resolve-scatter-update-by-transpose, IE.swap-operations (both pinned sites :486/:121), IE.swap-view-op-and-clamp — every module already ran in the corpus gate chains (the main `vpux_gate_check` stage list / `gqa_stage_list.rs`); the flip is pure registry bookkeeping, zero activation risk |
| **flipped gap→Emitter** (9, the new `BackendEntry::Emitter` marker) | VPUIP.DMAOutOfOrderOptimization (task_sections.rs), VPUMI40XX.ConvertFetchDmasToFetchTaskOps (add_placeholder_fetch_dmas_pwlm.rs), AddEnqueueOps / AddBootstrapWorkItems / LinkEnqueueTargets / UnrollEnqueueOps (work_items.rs), AddBootstrapBarriers (wlm_sections.rs), ELF.UpdateELFSectionFlags + ELF.SetCMXSymbolValue (blob.rs) — the logic runs at blob-emit time, byte-gated by the five full-blob gates; the pipeline-time entry is a recorded no-op BY DESIGN |
| **left gap** (3, false heuristic matches) | IE.adjust-convolution-shape (adjust_convolution_shape.cpp cited only inside mem_permute_processing.rs's recorded-gap list; the standalone pass is dump-proven corpus no-op, unimplemented), locverif.start-location-verifier (the generic `locverif/passes.cpp` basename matched unrelated `utils/passes.cpp` citers; not implemented), ELF.handle-alignment-requirements (shave_resources.rs borrows the one constant at :26; the pass is unimplemented) |

**Before/after (533 supply members):** translated 82→**89** (15.4→
**16.7%**); implemented-unregistered 19→**3**; NEW translated-emitter
**9 (1.7%)**; covered-in-some-form 32.0→**32.1%**; loud gap 152 and
silently-absent 210 unchanged (the 19 were already counted OUT of gap
by the census — the flip moves them from "unregistered" to properly
registered: the DEMAND registry's loud-gap rows fell 208→191 and its
translated rows rose 131→139 +9 emitter). All five byte gates green;
`zeolite blob` sha256 unchanged.

### 4.6 The stage39-opsie IE batch (registered vs modeled — the split)

Batch 1 of the 100%-coverage program transcribed the ENTIRE IE dialect
def surface into the `DialectRegistry`:

- **The tool**: `scripts/ie-td-transcribe.py` parses the IE tablegen
  op-definition grammar (def headers, base/trait lists nesting-aware,
  `ins`/`outs`/`region` tuples) in the pinned checkout and emits
  `src/vpux/ir/ie_ops_generated.rs` + the behavioral-follow-up ledger
  `docs/data/census/ie-behavioral-followups.tsv`. It SELF-VERIFIES: the
  emitted (def, mnemonic, file, line) set is diffed against
  `supply-ops.tsv` — 237/237 rows matched, the tool fails loudly on
  drift, so op coverage became mechanical.
- **The count**: 237 supply rows = **221 ops + 15 `OpInterface` defs +
  1 `NativeOpTrait` def** (the last 16 are interface/trait defs the
  supply census counts because their mnemonics contain "Op"; the
  registry carries them with their true `OpKind` so pass-level
  interface dispatch — `lookup_dialect("IE",
  "LayerWithPostOpInterface")` — is first-class). Semantic-.cpp
  citations resolved for all 237: 210 per-op files by snake-case, 12
  via a def-name method index (e.g. `IE_LeakyReluOp` lives in
  `prelu.cpp`, `IE_GroupConvolutionOp` in `convolution.cpp`,
  `IE_CGYieldOp`/`IE_StubOp` in `codegen_capsule.cpp`), 15 interface
  files.
- **What an entry carries**: name, kind, the .td citation
  (file:line + def name), the semantic .cpp citation, the trait list
  (`DeclareOpInterfaceMethods<X, ["m"]>` normalized to `X(m)`), the
  operand tuple, the attribute tuple (split by the stated
  Attr-type-name heuristic), the result tuple, the region list.
  Entries are DEFINITIONS — the vocabulary; the pass-level BEHAVIOR is
  separate work, recorded per op in the ledger
  (infer_return_types / verifier / custom_builders / regions /
  canonicalizer / fold flags, machine-detected from the .cpp), never
  faked.
- **The census split**: `modeled` (an op our IR/pass code REFERENCES —
  the old, behavior-adjacent metric) vs `registered` (a def the
  registry CARRIES — vocabulary). Before/after this batch: IE
  registered 0 → **237/237**; IE modeled 57 → 68 (the +11 is the
  stage38-regdebt/dsimport merges' `OpName` references, refreshed by
  this regeneration — the committed census files predated those
  merges; nothing in this batch adds modeled references).
- **Gates**: the five byte gates green, `zeolite blob` sha256
  795525b2…c96 unchanged (registry additions are additive vocabulary —
  nothing consumes the new entries yet), 5 new unit tests
  (`ie_ops_generated::tests`).

### 4.7 The stage39-opsrest remaining-dialects batch (the vocabulary phase COMPLETE)

Batch 3 — the FINAL ops batch — transcribed EVERY remaining dialect
def into the `DialectRegistry` and closed the op-coverage goal table
at **972/972 registered**. Full report: `docs/vpux-opsrest-report.md`.

- **The supply corrections landed FIRST** (evidence-backed, each
  pinned file:line): the census's 400-char mnemonic window crossed def
  boundaries (a phantom `Rodata` op manufactured from an
  `AttrConstraint` def; two PPETask ops carrying their neighbor's
  mnemonic), 2nd-template-arg mnemonics were missed (the ENTIRE VPUIP
  TaskOp family — 21 real ops absent from the committed census), and
  unprefixed def names parked in a `?` bucket (45 rows — the
  ELF/const/core trees spell def names bare). Corrected supply:
  **972 rows / 972 unique (dialect, mnemonic) pairs** (was 952/934
  with 3 collisions) — the honest denominator was never 934.
- **The batch**: `scripts/opsrest-td-transcribe.py` (the IE
  transcriber generalized to every dialect tree; supply-diffed row for
  row, `--check` drift guard) emitted
  `src/vpux/ir/opsrest_generated.rs` — **473 defs** (407 ops + 53
  interfaces + 13 traits) across VPUIP 57, VPUIPDPU 83, VPURT 9,
  Const 9, Shave 16, VPURegMapped 15, Bytecode 110, ELF 29,
  ELFNPU37XX 18, VPUMI37XX 21, VPUMI40XX 24, VPUASM 16, Core 7,
  Config 9, Net 6, HostExec 2, NPUReg40/50/60XX 14 each. All 473
  semantic-.cpp citations resolved (92 per-op files, 200 def-name
  method index, 48 class mentions, 48 interface files, 57 shared
  ops.cpp; 28 into transforms trees, marked). Behavioral debt
  machine-recorded in `opsrest-behavioral-followups.tsv`.
- **The scanner semantics unified** (OPSIE/OPSVPU RECONCILE):
  REGISTERED counts every registration form (incl. the VPU macros,
  previously missing — VPU read 24/262 registered); MODELED reverts to
  referenced-only (the generated tables no longer double-count).
  Final table: registered **972/972**, modeled 131/972 — the
  behavioral campaign's true starting line.
- **Also repaired**: the 5881ee6 merge left git conflict markers
  inside `coverage-ops.tsv` / `coverage-summary.json` (the committed
  census data was corrupted); the atomic regeneration replaces both.
  `coverage-passes.tsv` / `llm-gap.tsv` were never conflicted and are
  byte-identical to HEAD (translated 89, loud gap 152, absent 210 —
  the pass side is UNCHANGED by this batch).
- **Gates**: cargo test 1109/0, the five byte gates green, blob
  sha256 unchanged, fmt clean, generator `--check` no drift.

### The silently-absent list (owners)

Full list: `coverage-passes.tsv` (filter status `ABSENT`). The top
owner pipelines, with member counts:

| Owner (reference builder) | ABSENT members | What it is |
|---|---|---|
| `VPUIP::arch40xx::buildDefaultHWPipeline` | 29 | the deep VPUIP tail (profiling, WLM variants, DDR stack frames) |
| `IE::arch40xx::buildLowPrecisionPipeline` | 23 | the FQ/low-precision family — dead for f16 corpora, LIVE for any quantized LLM |
| `IE::buildAdjustForVPUPipeline` | 17 | shape/conv adjust conversions |
| `VPU::buildScfComputeOpsOutliningPipeline` | 16 | SCF outlining (parallel compile) |
| `IE::arch37xx::buildInitialLowPrecisionTransformationsPipeline` | 11 | the 37XX low-precision arm the 40XX pipeline still calls gated |
| `ShaveCodeGen::buildShaveCodeGenPipeline{IE,VPU,VPUIP}` | 27 | the shave codegen pipeline family |
| `VPU::buildInitCompilerPipeline` | 8 | initializePipeline — not assembled at all |
| `IE::buildDebatcherPipeline` | 4 | the debatcher — not assembled at all |
| `IE::buildDynamicShapeTransformationsPipeline` | 8 | dynamic-shape padding (LIVE for any real LLM input pipeline) |

## 5. The corpus-exercised subset vs the whole

The 5/5 byte-identical gates prove aggregate behavior on: RoPE, GQA+RoPE
(chunked), MatMul, a 2-layer static decoder, and MNIST-12. That corpus
exercises **~32% of the supply pipeline surface in some form, and 0 of
the 210 silently-absent members** (by construction — a silently-absent
member that fired would have broken the byte gates or crashed loudly).
The per-member EXECUTABLE no-op classification exists in full only for
the VPUIP tail (100 members, the fire-analysis tables in
`backend/npu40xx/tail.rs`); the IE/VPU phases have per-member fire data
only in the session reports (docs/vpux-dump-round*-report.md,
docs/data/zdec2-mem-permute-tail-firing-table.md) — machine-classifying
those phases per corpus entry is a recorded follow-up (§8).

## 6. The LLM demand side (the DeepSeek gap, ranked)

Input: the genai corpus entry
(`~/.cache/zeolite/deepseek-r1-1.5b-genai/`, the compilable OpenVINO
NPU genai export — see the dsgolden session's docs/vpux-dsgolden.md:
the real compiler ACCEPTS it, 1.53 GB blob, ~26 s compile). The census
parses the model's XML (read-only): **4559 layers, 31 distinct types**. STALE-BY-MERGES, NOW REFRESHED (stage39-opsie regeneration):
the committed `llm-gap.tsv` predated the stage38-dsimport frontend
completion — re-running the census now reports **0 types / 0 layers not
importable** (all 21 previously-missing parsers — Convert, Concat,
Slice, Unsqueeze, Broadcast, the RMSNorm quartet, SDPA, Swish, the RoPE
tail — landed in `frontend/ie.rs` by the dsimport session; see
docs/vpux-dsgolden.md). The import SURFACE is complete; the honest
remaining gap moved to the pass pipeline (which of the reference's
nGraph/IE passes fire on the 4787-op graph — the recorded next mile)
and the blob-side NETDESC comparison.

Ranked by layer count (the dependency-ordered work list):

| # | OV type | layers | note |
|---|---|---|---|
| 1 | Convert | 543 | the int4-gq decompression chains + f16 casts — the single biggest blocker and mostly mechanical |
| 2 | Concat | 117 | KV-cache writes + head joins |
| 3 | Slice | 113 | KV-cache reads |
| 4 | Unsqueeze | 69 | shape plumbing |
| 5 | Broadcast | 58 | attention mask |
| 6 | Power / ReduceMean / Sqrt / Divide | 57 each | the RMSNorm quartet (fuses to IE.RMSNorm — check `IE.fuse-rms-norm`, currently ABSENT) |
| 7 | ScaledDotProductAttention | 28 | IE.SDPA → the 40XX force-decomposition path (partially translated via FuseAttention/DecomposeAttention) |
| 8 | Swish | 28 | SwiLU FFN (the SwishFusion pattern is translated; the import parser is not) |
| 9 | ShapeOf 5, Range 3, Subtract 2, Squeeze 2, BitwiseAnd 2, Sin 1, Cos 1, LessEqual 1, ReduceProd 1, Select 1 | 19 | the RoPE/position-id tail |

Dependency order: ~~the frontend parsers first (all 21, they are the
first-mile stop)~~ — DONE (stage38-dsimport, the refresh above); the
next mile is the IE passes their graphs trigger — the census
cross-references each against §4: the low-precision family stays dead
(f16 model), but `IE.fuse-rms-norm`, the dynamic-shape
transformations, and the SDPA decomposition chain are all in the
silently-absent or gap classes TODAY. The full machine table:
`llm-gap.tsv` (now import-complete; keep it as the per-type layer-count
reference for the pass work).

## 7. The honest claim restatement

> **"100% byte-equivalence ON THE CORPUS"** — true, gated, and re-verified
> (5/5 entries, `vpux_gate_check`; `zeolite blob` sha256
> 795525b2…c96 unchanged). **This is not "100% of the compiler":** the
> census measures **16.7% of the reference NPU40XX default-hw pipeline
> translated** (18.4% counting the emitter-implemented class, 32.1%
> counting proven no-ops), **100% of the dialect-op surface REGISTERED
> as vocabulary — 972/972 defs across all 22 dialects (batches
> opsie/opsie-IE, opsvpu, opsrest; definitions with citations, NOT
> behavior — 131/972 referenced/modeled, the per-op verifier/builder
> surface is the machine-recorded follow-up, §4.6/§4.7)**,
> and **0 of 4559 layers of the first real-LLM target not yet
> importable** (stage38-dsimport covered all 21 types; the
> pass-pipeline translation is the remaining gap). The gap lists — 152 loud, 145 unconditionally
> silently-absent (210 incl. option-gated) — are enumerated, owned, and
> re-derivable (`coverage-passes.tsv`); they are the wave-4..8 backlog.

## 8. Census limitations + follow-ups (honest)

- The pass-name match is normalization-based; 46 demand names don't
  match any supply name (sub-pipeline structural markers and
  non-canonical gap ids — listed in `coverage-summary.json`). A registry
  id canonicalization pass would delete this class.
- **implemented-unregistered (was 19, now 3)**: stage38-regdebt
  audited every one of the 19 census rows: 16 were genuine (7 IE Pass
  modules flipped gap→pass in the registry; 9 emitter-implemented
  members flipped to the new `BackendEntry::Emitter` marker), and 3
  were heuristic FALSE matches, left as gaps with the reason recorded
  in §4. The registry no longer underreports translated work.
- "modeled" ops is an upper bound (a name referenced ≠ fully
  translated); a per-op verifier/serializer coverage table is the
  follow-up. stage39-opsie split the metric: `registered` (registry
  vocabulary, IE now 237/237) vs `modeled` (referenced by IR/pass
  code) — a registered def with no consumer is honest vocabulary, and
  the behavioral debt per def is machine-recorded in
  `ie-behavioral-followups.tsv` (the follow-up WORK LIST for the IE
  batch: infer_return_types, verifiers, builders per op).
- IE/VPU-phase per-member executable fire classification (the VPUIP
  tail has one) — needed before any "corpus proves X% no-op" claim
  beyond the tail.
- Conversion patterns are count-compared (141 vs 162), not
  name-mapped yet.

Gates: `cargo test` 1103 passed / 3 failed — the failures are the
DOCUMENTED pre-existing compile-perf flaps (gqa4/zdec6/zdec7
`_compile_perf`, load-sensitive: the box ran load-average ~19 from the
parallel opsvpu/lit/dsngraph sessions; gqa4 re-passed solo at ratio
1.108 vs the 1.2 gate, and zdec6 reproduced the failure AT THE PARENT
COMMIT under the same load — verified environmental by A/B, the
dsimport session's method). fmt clean. Every cargo invocation through
`scripts/build-sem.sh`. Goldens and the parallel sessions' worktrees
untouched (dsgolden read only).
